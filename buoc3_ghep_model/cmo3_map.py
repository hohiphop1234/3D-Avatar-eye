"""Đọc main.xml của .cmo3: với mỗi ArtMesh -> id, uv (trong cmo3), ảnh nguồn (CImageResource) và phép biến đổi.
  py -3.11 cmo3_map.py FILE.cmo3 [id ...]
"""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "live2d", "tham_khao"))
import caff  # noqa: E402


def blocks(xml, tag):
    """{xs.id: nội dung khối} cho các thẻ <tag ... xs.id="#n"> ... </tag> (không lồng cùng tên)."""
    out = {}
    for m in re.finditer(rf'<{tag}\b[^>]*xs\.id="(#\d+)"[^>]*>(.*?)</{tag}>', xml, re.S):
        out[m.group(1)] = m.group(2)
    return out


def artmeshes(xml):
    tex = blocks(xml, "GTexture2D"); res = {}
    for m in re.finditer(r'<CImageResource width="(\d+)" height="(\d+)"[^>]*xs\.id="(#\d+)"[^>]*>\s*<file xs\.n="imageFileBuf" path="([^"]+)"', xml):
        res[m.group(3)] = (int(m.group(1)), int(m.group(2)), m.group(4))
    out = {}
    for m in re.finditer(r'<CArtMeshSource\b[^>]*xs\.id="#\d+"[^>]*>(.*?)</CArtMeshSource>', xml, re.S):
        b = m.group(1)
        i = re.search(r'<CDrawableId xs\.n="id" idstr="([^"]+)"', b)
        uv = re.search(r'<float-array xs\.n="uvs" count="\d+">([^<]*)<', b)
        t = re.search(r'<GTexture2D xs\.n="texture" xs\.ref="(#\d+)"', b)
        if not (i and uv and t):
            continue
        tb = tex[t.group(1)]
        r = re.search(r'<CImageResource xs\.n="srcImageResource" xs\.ref="(#\d+)"', tb).group(1)
        a = re.search(r'transformImageResource01toLogical01" m00="([^"]+)" m01="([^"]+)" m02="([^"]+)" m10="([^"]+)" m11="([^"]+)" m12="([^"]+)"', tb)
        name = re.search(r'<s xs\.n="name">([^<]*)<', tb)
        out[i.group(1)] = dict(uv=[float(v) for v in uv.group(1).split()], tex=t.group(1), texname=name.group(1) if name else "",
                               res=res[r], affine=[float(v) for v in a.groups()])
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    xml = caff.read_main(sys.argv[1]).decode("utf-8")
    A = artmeshes(xml)
    for k in sys.argv[2:] or sorted(A):
        a = A[k]
        print(f"{k:12s} tex={a['tex']:6s} {a['texname']:14s} res={a['res']} affine={a['affine']} nuv={len(a['uv']) // 2}")
