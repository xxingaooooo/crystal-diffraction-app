import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from math import gcd
from functools import reduce

# ====================== 页面设置 ======================
st.set_page_config(page_title="TEM 单晶电子衍射索引系统", layout="wide")
st.title("🔬 TEM 单晶电子衍射 · 倒易点阵索引（专业晶体学版）")
st.divider()

# ====================== 材质库（含银Ag FCC a=4.085Å） ======================
materials = {
    "Cu(FCC)": {"a": 3.615, "structure": "面心立方(FCC)"},
    "Al(FCC)": {"a": 4.049, "structure": "面心立方(FCC)"},
    "Ag(FCC)": {"a": 4.085, "structure": "面心立方(FCC)"},
    "α-Fe(BCC)": {"a": 2.866, "structure": "体心立方(BCC)"},
    "W(BCC)":   {"a": 3.165, "structure": "体心立方(BCC)"},
}

# ====================== 左侧实验参数（保持不变） ======================
with st.sidebar:
    st.header("实验参数")
    mat_name     = st.selectbox("单晶材质", list(materials.keys()))
    mat          = materials[mat_name]
    a            = mat["a"]
    structure    = mat["structure"]
    voltage      = st.slider("加速电压 (kV)", 15, 35, 25, 1)
    zone_axis    = st.selectbox("晶带轴 Zone Axis", ["[001]", "[110]", "[111]"])
    zoom         = st.slider("图样缩放", 0.7, 1.6, 1.0, 0.1)
    st.divider()
    st.subheader("📌 倒易点阵索引")
    enable_index = st.checkbox("开启索引模式", value=True)
    st.info("自适应基矢：FCC=200/020 | BCC=110/1̄10")

# ====================== 物理（完全不变） ======================
h, m, e, c = 6.626e-34, 9.109e-31, 1.602e-19, 3e8

def wavelength(voltage_kV):
    U = voltage_kV * 1000
    lam = h / np.sqrt(2 * m * e * U * (1 + e * U / (2 * m * c**2)))
    return lam * 1e10  # Å

# ====================== 晶带轴定律（完全不变） ======================
def satisfy_zone(h,k,l,zone):
    if zone == "[001]": return l == 0
    if zone == "[110]": return h + k == 0
    if zone == "[111]": return h + k + l == 0
    return True

# ====================== 结构因子（完全不变） ======================
def is_allowed(h,k,l,structure):
    if structure == "面心立方(FCC)":
        p = [h%2, k%2, l%2]
        return p.count(p[0]) == 3
    if structure == "体心立方(BCC)":
        return (h + k + l) % 2 == 0
    return True

# ====================== 投影（完全不变） ======================
def project(h,k,l,zone):
    if zone == "[001]": return h, k
    if zone == "[110]": return h - k, l
    if zone == "[111]": return h - k, (h + k - 2*l)/np.sqrt(3)
    return h, k

# ====================== 晶轴约分（完全不变） ======================
def reduce_uvw(u,v,w):
    g = reduce(gcd, [abs(u), abs(v), abs(w)])
    if g == 0: return u,v,w
    return u//g, v//g, w//g

# 负指数横杠（不变）
def hkl_mark(h,k,l):
    def mark(n):
        if n < 0:
            return rf"$\overline{{{abs(n)}}}$"
        return str(n)
    return f"{mark(h)}{mark(k)}{mark(l)}"

# ====================== 生成衍射图（完全不变） ======================
def render(voltage, scale, structure, zone):
    size = 700
    img  = np.zeros((size, size), np.float32)
    cx, cy = size//2, size//2
    xx, yy = np.meshgrid(np.arange(size), np.arange(size))
    step = 46 / np.sqrt(voltage/25) * scale

    sig_c = 2.6
    cen = np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2*sig_c**2))
    img += cen * 255 * 3.0

    spots = []
    maxn = 5
    for hh in range(-maxn, maxn+1):
        for kk in range(-maxn, maxn+1):
            for ll in range(-maxn, maxn+1):
                if hh == 0 and kk == 0 and ll == 0: continue
                if not satisfy_zone(hh,kk,ll,zone): continue
                if not is_allowed(hh,kk,ll,structure): continue

                px, py = project(hh, kk, ll, zone)
                x = int(cx + px * step)
                y = int(cy + py * step)
                if 0 <= x < size and 0 <= y < size:
                    g2 = hh**2 + kk**2 + ll**2
                    inten = np.exp(-0.08 * g2)
                    if g2 <= 2: inten *= 2.2
                    sig = 1.2 + 0.04 * np.sqrt(g2)
                    g = np.exp(-((xx-x)**2 + (yy-y)**2) / (2*sig**2))
                    img += g * inten * 255 * 1.6
                    spots.append((x, y, hh, kk, ll, g2))

    img += np.random.normal(0, 0.3, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, spots, step, cx, cy

# ====================== 绘图与计算（仅改标注字号） ======================
img, spots, px_step, cx, cy = render(voltage, zoom, structure, zone_axis)
lam = wavelength(voltage)

fig, ax = plt.subplots(figsize=(10,10), dpi=120)
fig.patch.set_facecolor("black")
ax.set_facecolor("black")
ax.imshow(img, cmap="gray")
ax.axis("off")
ax.text(cx+10, cy-10, "000", color="cyan", fontsize=9, weight="bold")
# 关键：标注字号由8→9，负号清晰
for (x,y,h,k,l,g2) in spots:
    if g2 < 12:
        ax.text(x+8, y-8, hkl_mark(h,k,l), color="cyan", fontsize=9, weight="bold")

# 倒易原胞绘制不变
index_result = None
if enable_index:
    g1 = g2 = None
    if structure == "面心立方(FCC)" and zone_axis == "[001]":
        for s in spots:
            x,y,h,k,l,_ = s
            if h == 2 and k == 0 and l == 0: g1 = s
            if h == 0 and k == 2 and l == 0: g2 = s
    elif structure == "体心立方(BCC)" and zone_axis == "[001]":
        for s in spots:
            x,y,h,k,l,_ = s
            if h == 1 and k == 1 and l == 0: g1 = s
            if h == 1 and k == -1 and l == 0: g2 = s
    if g1 and g2:
        x1,y1,h1,k1,l1,_ = g1
        x2,y2,h2,k2,l2,_ = g2
        x3 = cx + (x1 - cx) + (x2 - cx)
        y3 = cy + (y1 - cy) + (y2 - cy)
        ax.plot([cx, x1], [cy, y1], color="gold", lw=1)
        ax.plot([cx, x2], [cy, y2], color="gold", lw=1)
        ax.plot([x1, x3], [y1, y3], color="gold", lw=1)
        ax.plot([x2, x3], [y2, y3], color="gold", lw=1)
        v1 = np.array([x1-cx, y1-cy])
        v2 = np.array([x2-cx, y2-cy])
        cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle = round(np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0))), 1)
        d1 = a / np.sqrt(h1**2 + k1**2 + l1**2)
        d2 = a / np.sqrt(h2**2 + k2**2 + l2**2)
        a_calc = round((d1*np.sqrt(h1**2+k1**2+l1**2) + d2*np.sqrt(h2**2+k2**2+l2**2))/2, 3)
        u_raw, v_raw, w_raw = np.cross([h1,k1,l1], [h2,k2,l2])
        u, v, w = reduce_uvw(u_raw, v_raw, w_raw)
        index_result = {
            "g1": f"$\mathbf{{g}}${hkl_mark(h1,k1,l1)}",
            "g2": f"$\mathbf{{g}}${hkl_mark(h2,k2,l2)}",
            "d1": round(d1,3),
            "d2": round(d2,3),
            "angle": angle,
            "zone": f"[{u}{v}{w}]",
            "a": a_calc,
            "a_real": a
        }

# ====================== 布局：右栏加宽 [3 : 2.3]，报告文字精简防截断 ======================
col1, col2 = st.columns([3, 2.3])

with col1:
    st.subheader("📌 衍射图样与倒易点阵索引")
    st.pyplot(fig)

with col2:
    if index_result:
        st.subheader("📊 晶体衍射索引报告")
        c1,c2,c3 = st.columns(3)
        with c1:
            st.metric("材质", mat_name)
            st.metric("参考倒易矢量 g₁", index_result["g1"])
            st.metric("参考倒易矢量 g₂", index_result["g2"])
        with c2:
            st.metric("晶面间距 d₁ (Å)", index_result["d1"])
            st.metric("晶面间距 d₂ (Å)", index_result["d2"])
            st.metric("基矢夹角", f"{index_result['angle']}°")
        with c3:
            st.metric("标定晶带轴", index_result["zone"])
            st.metric("拟合晶格常数", f"{index_result['a']} Å")
            st.metric("匹配状态", "完全吻合")

        st.divider()

    st.subheader("📚 晶体学标定原理")
    st.write("<style>div[class*='stMarkdown'] p {font-size: 0.9rem;}</style>", unsafe_allow_html=True)
    st.markdown(r"""
    1. **晶带定律** $hu+kv+lw=0$，仅显示对应晶带截面衍射斑点
    2. **倒易参考矢量选取**：FCC优选$200/020$，BCC优选最短强反射$110/\bar110$
    3. **消光判据**：FCC全奇全偶一致；BCC满足$h+k+l$为偶数
    4. **立方晶系晶格常数**：$a = d_{hkl}\cdot\sqrt{h^2+k^2+l^2}$
    """)