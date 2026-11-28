"""Animated 3D phased-array antenna hero (three.js, loaded from cdnjs) used on the start page."""
import pathlib

_JS = (pathlib.Path(__file__).resolve().parent / "assets" / "hero.js").read_text(encoding="utf-8")

_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;overflow:hidden;background:radial-gradient(ellipse at 50% 35%,#12305c 0%,#060b18 72%);
font-family:'Segoe UI',Roboto,Arial,sans-serif}
#c{position:absolute;left:0;top:0;width:100%;height:100%;display:block;cursor:grab}
.hud{position:absolute;left:0;right:0;top:5%;text-align:center;pointer-events:none}
.hud h1{margin:0;font-size:clamp(30px,5.2vw,64px);letter-spacing:2px;font-weight:800;
background:linear-gradient(90deg,#4cc9ff,#8affc1,#4cc9ff);-webkit-background-clip:text;background-clip:text;color:transparent;
text-shadow:0 0 30px rgba(76,201,255,.25)}
.hud p{margin:10px 0 0;font-size:clamp(11px,1.5vw,17px);color:#9fc3e6;letter-spacing:5px;text-transform:uppercase}
.chips{position:absolute;bottom:3%;width:100%;text-align:center;pointer-events:none}
.chip{display:inline-block;margin:4px 5px;padding:6px 15px;border:1px solid #2d6da3;border-radius:20px;color:#bfe3ff;
background:rgba(10,30,60,.55);font-size:13px;backdrop-filter:blur(4px)}
.hint{position:absolute;right:14px;top:12px;color:#5f86b3;font-size:12px;pointer-events:none}
</style></head><body>
<canvas id="c"></canvas>
<div class="hud"><h1>__TITLE__</h1><p>__SUB__</p></div>
<div class="hint">drag to rotate</div>
<div class="chips">__CHIPS__</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>__JS__</script>
</body></html>"""


def hero_html(title, subtitle, chips):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    return (_HTML.replace("__TITLE__", title).replace("__SUB__", subtitle)
            .replace("__CHIPS__", chip_html).replace("__JS__", _JS))
