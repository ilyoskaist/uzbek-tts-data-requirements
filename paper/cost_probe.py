"""O'qitishning bir qadami: GPU xotirasi (cho'qqi), qadam vaqti va FLOPs — haqiqiy o'qitish kodida qisqa o'lchov.

GPU BO'SH bo'lishi kerak (boshqa o'qitish ketayotgan bo'lsa, vaqt va xotira noto'g'ri chiqadi). Odatda
scripts/measure_compute.sh orqali ishga tushiriladi.

  # vitsenv, loyiha papkasida (30 soatlik VITS maʼlumoti, batch 32, bf16 — asosiy o'qitish sozlamalari)
  python paper/cost_probe.py vits --data work/vits --out-json paper/compute_cost/probe_vits.json
  # f5env (F5-TTS o'rnatilgan muhit); --dataset — 30 soatlik F5 maʼlumoti nomi (data/<nom>_pinyin)
  python paper/cost_probe.py f5 --dataset uzbek_feruza --out-json paper/compute_cost/probe_f5.json

Qanday o'lchanadi: o'qitish odatdagidek boshlanadi (VITS: scripts/train_vits.py, F5: f5_tts finetune_cli.py, xuddi
o'sha argumentlar bilan), --warm qadamdan keyin --timed qadam davomida o'rtacha qadam vaqti (maʼlumot yuklash
bilan) va torch.cuda.max_memory_allocated/reserved o'lchanadi; so'ng --flop-steps qadam torch FlopCounterMode bilan
(oldinga + orqaga hisob; VITS'da generator va diskriminator) sanaladi. Keyin natija JSON'ga yoziladi, vaqtinchalik
papkalar o'chiriladi va jarayon to'xtaydi. Hech qanday asosiy checkpoint'ga tegilmaydi.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Probe:
    def __init__(self, a, cleanup, info):
        self.warm, self.timed, self.flop_steps, self.out = a.warm, a.timed, a.flop_steps, a.out_json
        self.cleanup, self.info = cleanup, info
        self.n, self.flops, self.frames, self.flop_frames, self.flop_shapes = 0, [], [], [], []

    def step_start(self, frames=None, shape=None):
        """Har qadam boshida chaqiriladi; True — bu qadam FLOPs bilan sanalsin."""
        import torch
        n = self.n
        self.n += 1
        if n == self.warm:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.t0 = time.perf_counter()
        elif n == self.warm + self.timed:
            torch.cuda.synchronize()
            self.step_s = (time.perf_counter() - self.t0) / self.timed
            self.mem_alloc = torch.cuda.max_memory_allocated() / 2 ** 30
            self.mem_res = torch.cuda.max_memory_reserved() / 2 ** 30
            print(f"[probe] {self.timed} qadam: {self.step_s:.3f} s/qadam, xotira {self.mem_alloc:.1f} GB "
                  f"(ajratilgan), {self.mem_res:.1f} GB (rezerv)", flush=True)
        if n % 50 == 0:
            print(f"[probe] qadam {n}", flush=True)
        counting = n >= self.warm + self.timed
        if frames is not None:
            (self.flop_frames if counting else self.frames).append(frames)
            if counting:
                self.flop_shapes.append(shape)
        return counting

    def flop_done(self, flops):
        self.flops.append(flops)
        print(f"[probe] FLOPs/qadam: {flops:.3e}", flush=True)
        if len(self.flops) >= self.flop_steps:
            self.finish()

    def finish(self):
        import torch
        mean = sum(self.flops) / len(self.flops)
        res = {**self.info, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "warm_steps": self.warm, "timed_steps": self.timed, "step_s": round(self.step_s, 4),
               "mem_alloc_gb": round(self.mem_alloc, 2), "mem_reserved_gb": round(self.mem_res, 2),
               "flop_steps": len(self.flops), "flops_per_update": mean,
               "flops_min": min(self.flops), "flops_max": max(self.flops)}
        if self.flop_frames:
            padded = [b * t for b, t in self.flop_shapes]
            res.update({"frames_per_update": sum(self.frames) / max(1, len(self.frames)),
                        "flops_per_padded_frame": sum(self.flops) / sum(padded),
                        "flop_batches": self.flop_shapes})
        os.makedirs(os.path.dirname(os.path.abspath(self.out)), exist_ok=True)
        json.dump(res, open(self.out, "w"), indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "flop_batches"}, indent=1))
        print(f"-> {self.out}", flush=True)
        for p in self.cleanup:
            if os.path.islink(p):
                os.unlink(p)
            elif os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
        sys.stdout.flush()
        # DataLoader worker jarayonlari stdout'ni (tee) ushlab qolmasin: ular ham to'xtatiladi
        import multiprocessing as mp
        for c in mp.active_children():
            c.kill()
        os._exit(0)


def run_vits(a):
    sys.path.insert(0, os.path.join(PROJ, "scripts"))
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    import train_vits
    import trainer as trainer_mod

    T = trainer_mod.Trainer
    if not hasattr(T, "train_step"):
        sys.exit("trainer.Trainer.train_step topilmadi — coqui trainer versiyasi boshqacha; menga xabar bering")
    tmp = tempfile.mkdtemp(prefix="cost_probe_vits_", dir=os.path.expanduser(a.tmp))
    probe = Probe(a, [tmp], {"system": "VITS", "batch": a.batch, "data": a.data})
    orig = T.train_step

    def train_step(self, *args, **kw):
        if not probe.step_start():
            return orig(self, *args, **kw)
        fc = FlopCounterMode(display=False)
        with fc:
            r = orig(self, *args, **kw)
        torch.cuda.synchronize()
        probe.flop_done(fc.get_total_flops())
        return r

    T.train_step = train_step
    train_vits.main(["--data", a.data, "--out", tmp, "--run-name", "cost_probe", "--light-eval",
                     "--step-lr-ref", "243", "--max-steps", "200000", "--batch", str(a.batch)])
    sys.exit("o'qitish o'lchov tugamasdan to'xtadi — --warm/--timed ni kamaytiring")


def run_f5(a):
    os.environ.setdefault("ACCELERATE_MIXED_PRECISION", "bf16")
    import runpy
    from importlib.resources import files

    import torch
    from accelerate import Accelerator
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode
    from f5_tts.model.cfm import CFM

    root = os.path.abspath(str(files("f5_tts").joinpath("../..")))
    src = os.path.join(root, "data", f"{a.dataset}_pinyin")
    if not os.path.isfile(os.path.join(src, "raw.arrow")):
        have = sorted(os.path.basename(p) for p in os.listdir(os.path.join(root, "data")))
        sys.exit(f"{src} da raw.arrow yo'q. Mavjud: {have}")
    name = "cost_probe_f5"
    link, ck = os.path.join(root, "data", f"{name}_pinyin"), os.path.join(root, "ckpts", name)
    for p in (link, ck):
        if os.path.lexists(p):
            sys.exit(f"{p} allaqachon bor (oldingi o'lchovdan qolgan) — o'chirib, qayta ishga tushiring")
    os.symlink(src, link)
    probe = Probe(a, [link, ck], {"system": "F5-TTS", "batch_frames": 9600, "dataset": a.dataset})
    st = {}
    orig_fwd, orig_bwd = CFM.forward, Accelerator.backward

    def fwd(self, inp, *args, lens=None, **kw):
        frames = int(lens.sum()) if lens is not None else inp.shape[0] * inp.shape[1]
        if probe.step_start(frames, [int(inp.shape[0]), int(inp.shape[1])]):
            # cuDNN attention uchun FlopCounter formulasi bo'lmasligi mumkin: sanaladigan backend'lar
            st["k"] = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
            st["k"].__enter__()
            st["fc"] = FlopCounterMode(display=False)
            st["fc"].__enter__()
        return orig_fwd(self, inp, *args, lens=lens, **kw)

    def bwd(self, loss, **kw):
        r = orig_bwd(self, loss, **kw)
        if "fc" in st:
            fc = st.pop("fc")
            fc.__exit__(None, None, None)
            st.pop("k").__exit__(None, None, None)
            torch.cuda.synchronize()
            probe.flop_done(fc.get_total_flops())
        return r

    CFM.forward, Accelerator.backward = fwd, bwd
    cli = str(files("f5_tts").joinpath("train/finetune_cli.py"))
    os.chdir(root)
    sys.argv = [cli, "--exp_name", "F5TTS_v1_Base", "--dataset_name", name, "--finetune", "--tokenizer", "pinyin",
                "--learning_rate", "1e-5", "--batch_size_per_gpu", "9600", "--batch_size_type", "frame",
                "--max_samples", "64", "--grad_accumulation_steps", "1", "--max_grad_norm", "1.0", "--epochs", "1",
                "--num_warmup_updates", "1000", "--save_per_updates", "1000000000",
                "--last_per_updates", "1000000000"]
    try:
        runpy.run_path(cli, run_name="__main__")
    finally:
        for p in (link, ck):
            if os.path.islink(p):
                os.unlink(p)
            elif os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
    sys.exit("o'qitish o'lchov tugamasdan to'xtadi")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system", choices=["vits", "f5"])
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--warm", type=int, default=30, help="o'lchovdan oldingi qizdirish qadamlari")
    ap.add_argument("--timed", type=int, default=300, help="vaqt va xotira o'lchanadigan qadamlar")
    ap.add_argument("--flop-steps", type=int, default=20)
    ap.add_argument("--data", default="work/vits", help="VITS: 30 soatlik maʼlumot papkasi")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tmp", default="~", help="VITS vaqtinchalik run papkasi shu yerda yaratiladi")
    ap.add_argument("--dataset", default="uzbek_feruza", help="F5: data/<dataset>_pinyin")
    a = ap.parse_args(argv)
    a.out_json = os.path.abspath(os.path.expanduser(a.out_json))   # F5 rejimi papkani almashtiradi
    import torch
    if not torch.cuda.is_available():
        sys.exit("CUDA yo'q")
    run_vits(a) if a.system == "vits" else run_f5(a)


if __name__ == "__main__":
    main()
