"""Build Paper_2.pdf: identical to HybridMIRNet_IEEE_Paper.pdf but with all ± std values removed."""

import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def strip_std(text: str) -> str:
    text = re.sub(r"\s*±\s*\d+(?:\.\d+)?", "", text)
    text = text.replace("(mean ± std, ddof=1)", "(mean across 3 seeds)")
    text = text.replace("(Mean ± Std.)", "(Mean)")
    text = text.replace("(mean ± std)", "(mean)")
    return text


def main():
    import ieee_paper_content_v2 as ipc
    import build_ieee_pdf as bip

    # Clean std from prose, captions, and table captions in memory
    for k, lst in ipc.SECTIONS.items():
        ipc.SECTIONS[k] = [strip_std(p) for p in lst]
    for k, v in ipc.FIG_CAPTIONS.items():
        ipc.FIG_CAPTIONS[k] = strip_std(v)
    for k, v in ipc.TABLE_CAPTIONS.items():
        ipc.TABLE_CAPTIONS[k] = strip_std(v)

    # Patch build_ieee_pdf source in memory so Table VII / X / notes also omit ± std,
    # and redirect output to Paper_2.pdf without touching HybridMIRNet_IEEE_Paper.pdf.
    bip_path = os.path.join(ROOT, "scripts", "build_ieee_pdf.py")
    with open(bip_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Redirect fig_image to JPEG-compressed cache so Paper_2.pdf stays portal-friendly (~3-6 MB)
    # without modifying any original PNGs or legacy PDFs.
    cache_dir = os.path.join(ROOT, ".cache_paper2_imgs")
    os.makedirs(cache_dir, exist_ok=True)
    comp_helper = f'''
def _p2_opt_img(path):
    import hashlib
    from PIL import Image as _PI
    if "equations" in path or not path.lower().endswith(".png"):
        return path
    st = os.stat(path)
    key = hashlib.md5(f"{{path}}:{{st.st_size}}:{{st.st_mtime_ns}}".encode()).hexdigest()[:12]
    out_j = os.path.join(r"{cache_dir}", key + ".jpg")
    if not os.path.isfile(out_j):
        with _PI.open(path) as im:
            im = im.convert("RGB")
            if im.width > 1600:
                nh = int(im.height * (1600.0 / im.width))
                im = im.resize((1600, nh), _PI.LANCZOS)
            im.save(out_j, format="JPEG", quality=86, optimize=True)
    return out_j
'''
    src = src.replace('def fig_image(', comp_helper + '\ndef fig_image(')
    src = src.replace('    img = RLImage(path, width=width, height=height)', '    img = RLImage(_p2_opt_img(path), width=width, height=height)')
    src = src.replace('    items_with_path = [(', '    items_with_path = [(')
    src = src.replace('RLImage(os.path.join(ROOT, rp),', 'RLImage(_p2_opt_img(os.path.join(ROOT, rp)),')
    src = src.replace('RLImage(p,', 'RLImage(_p2_opt_img(p),')
    src = src.replace('±{np.std(p_v, ddof=1):.2f}', '')
    src = src.replace('±{np.std(s_v, ddof=1):.3f}', '')
    src = src.replace('±{np.std(l_v, ddof=1):.3f}', '')
    src = src.replace('±{np.std(e_v, ddof=1):.1f}', '')
    src = src.replace('; mean ± std, ddof=1', '; mean')
    src = src.replace('±{s[key][f\'{m}_std\']:.1f}', '')
    src = src.replace('±{s[key][f\'{m}_std\']:.2f}', '')
    src = src.replace('"HybridMIRNet_IEEE_Paper.pdf"', '"Paper_2.pdf"')
    src = src.replace('shutil.copy2(OUT_PDF, OUT_PDF_10)', 'pass')
    src = src.replace('shutil.copyfile(OUT_PDF, OUT_PDF_10)', 'pass')
    src = src.replace(' and {OUT_PDF_10}', '')

    ns = {"__file__": bip_path, "__name__": "__main__"}
    exec(compile(src, bip_path, "exec"), ns)

    out_p2 = os.path.join(ROOT, "Paper_2.pdf")
    if os.path.isfile(out_p2):
        print(f"Generated {out_p2} ({os.path.getsize(out_p2)/1024:.1f} KB) without ± std values.")


if __name__ == "__main__":
    main()

