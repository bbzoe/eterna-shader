import { useState, useRef, useEffect, useCallback } from "react";
import * as THREE from "three";

/* ═══════════════════════════════════════════════════════════════
   GLSL SHADERS
   ═══════════════════════════════════════════════════════════════ */

const VERT = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const FRAG = `
precision highp float;
uniform float uTime, uSpeed, uSpacing, uThickness, uDistortion, uSoftness;
uniform float uNoise, uGlow, uShowBg, uHasTexture;
uniform sampler2D uTexture;
uniform vec2 uResolution, uImageSize;
varying vec2 vUv;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
  vec2 uv = vUv;
  float cR = uResolution.x / uResolution.y;
  float iR = uImageSize.x / uImageSize.y;
  vec2 iUv = uv;
  if (iR > cR) { float s = cR / iR; iUv.y = (iUv.y - 0.5) / s + 0.5; }
  else { float s = iR / cR; iUv.x = (iUv.x - 0.5) / s + 0.5; }

  float scrolledY = iUv.y * uSpacing - uTime * uSpeed;
  float wave = fract(scrolledY);
  float smoothDisp = wave * uDistortion;
  float stepsN = max(2.0, uSpacing * 0.5);
  float hardDisp = floor(wave * stepsN) / stepsN * uDistortion;
  float disp = mix(hardDisp, smoothDisp, uSoftness);
  vec2 dUv = iUv + vec2(disp, 0.0);

  float gapHalf = (1.0 - uThickness) * 0.5;
  float bandMask = smoothstep(0.0, 0.02 + uSoftness * 0.05, wave - gapHalf)
                 * smoothstep(0.0, 0.02 + uSoftness * 0.05, (1.0 - gapHalf) - wave);
  bandMask = mix(bandMask, 1.0, step(0.98, uThickness));

  bool inBounds = dUv.x >= 0.0 && dUv.x <= 1.0 && dUv.y >= 0.0 && dUv.y <= 1.0;
  vec4 tex = vec4(0.0);
  if (inBounds && uHasTexture > 0.5) tex = texture2D(uTexture, dUv);
  tex.a *= bandMask;

  float nearEdge = min(wave, 1.0 - wave);
  float glowMask = smoothstep(gapHalf + 0.08, gapHalf, nearEdge);
  float contentProbe = uHasTexture > 0.5 ? texture2D(uTexture, iUv).a : 0.0;
  float glowStr = glowMask * uGlow * 1.5 * contentProbe;
  tex.rgb += vec3(0.8, 0.8, 0.8) * glowStr;
  tex.a = max(tex.a, glowStr * 0.5);

  float grain = (hash(vUv * uResolution + uTime * 137.0) - 0.5) * uNoise * 0.55;
  tex.rgb += vec3(grain) * max(tex.a, uShowBg);

  if (uShowBg > 0.5) {
    vec3 bg = vec3(0.04, 0.04, 0.04);
    float dotX = smoothstep(0.42, 0.5, abs(fract(uv.x * 50.0) - 0.5));
    float dotY = smoothstep(0.42, 0.5, abs(fract(uv.y * 50.0) - 0.5));
    bg += dotX * dotY * 0.02;
    gl_FragColor = vec4(mix(bg, tex.rgb, tex.a), 1.0);
  } else {
    gl_FragColor = tex;
  }
}
`;

/* ═══════════════════════════════════════════════════════════════
   INLINE GIF ENCODER (no external dependencies)
   ═══════════════════════════════════════════════════════════════ */

function encodeGif(framesData, w, h, delayCs) {
  const buf = [];
  const w8 = (v) => buf.push(v & 0xff);
  const w16 = (v) => { w8(v); w8(v >> 8); };
  const wS = (s) => { for (let i = 0; i < s.length; i++) w8(s.charCodeAt(i)); };

  // Build global palette from all frames (simple median-cut)
  const palette = buildPalette(framesData, w, h);

  // Header
  wS("GIF89a");
  w16(w); w16(h);
  w8(0xf7); // GCT present, 8-bit color, size=256
  w8(0); w8(0);

  // Global Color Table
  for (let i = 0; i < 768; i++) w8(palette[i]);

  // Netscape looping extension
  w8(0x21); w8(0xff); w8(11);
  wS("NETSCAPE2.0");
  w8(3); w8(1); w16(0); w8(0);

  for (const frame of framesData) {
    const indexed = mapToPalette(frame, palette, w * h);

    // Graphics Control Extension
    w8(0x21); w8(0xf9); w8(4);
    w8(0x04); // disposal=1 (leave), no transparency
    w16(delayCs);
    w8(0); w8(0);

    // Image Descriptor
    w8(0x2c);
    w16(0); w16(0); w16(w); w16(h);
    w8(0); // no local color table

    // LZW encode
    lzwEncode(indexed, 8, buf);
  }

  w8(0x3b); // trailer
  return new Blob([new Uint8Array(buf)], { type: "image/gif" });
}

function buildPalette(frames, w, h) {
  // Sample colors from first frame + uniform palette blend
  const pal = new Uint8Array(768);
  const counts = new Map();
  const data = frames[0];
  const step = Math.max(1, Math.floor(data.length / 4 / 5000)); // sample ~5000 pixels

  for (let i = 0; i < data.length; i += 4 * step) {
    const r = data[i] >> 3, g = data[i + 1] >> 3, b = data[i + 2] >> 3;
    const key = (r << 10) | (g << 5) | b;
    counts.set(key, (counts.get(key) || 0) + 1);
  }

  // Sort by frequency, take top 256
  const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 256);

  for (let i = 0; i < 256; i++) {
    if (i < sorted.length) {
      const k = sorted[i][0];
      pal[i * 3] = ((k >> 10) & 31) << 3;
      pal[i * 3 + 1] = ((k >> 5) & 31) << 3;
      pal[i * 3 + 2] = (k & 31) << 3;
    } else {
      // Fill remaining with grayscale
      const v = Math.round((i - sorted.length) / (256 - sorted.length) * 255);
      pal[i * 3] = pal[i * 3 + 1] = pal[i * 3 + 2] = v;
    }
  }
  return pal;
}

function mapToPalette(data, pal, pixelCount) {
  // Build lookup cache for speed (quantized to 5-bit per channel)
  const cache = new Map();
  const out = new Uint8Array(pixelCount);

  for (let i = 0; i < pixelCount; i++) {
    const off = i * 4;
    const r = data[off] >> 3, g = data[off + 1] >> 3, b = data[off + 2] >> 3;
    const key = (r << 10) | (g << 5) | b;

    if (cache.has(key)) {
      out[i] = cache.get(key);
      continue;
    }

    // Find nearest palette color
    let best = 0, bestD = Infinity;
    const rr = r << 3, gg = g << 3, bb = b << 3;
    for (let j = 0; j < 256; j++) {
      const dr = rr - pal[j * 3], dg = gg - pal[j * 3 + 1], db = bb - pal[j * 3 + 2];
      const d = dr * dr + dg * dg + db * db;
      if (d < bestD) { bestD = d; best = j; }
      if (d === 0) break;
    }
    cache.set(key, best);
    out[i] = best;
  }
  return out;
}

function lzwEncode(pixels, colorDepth, buf) {
  const minCodeSize = colorDepth;
  const clearCode = 1 << minCodeSize;
  const eoiCode = clearCode + 1;

  let codeSize = minCodeSize + 1;
  let nextCode = eoiCode + 1;
  const maxDictSize = 4096;

  // Dictionary: key = string of code + pixel, value = code
  let dict = new Map();
  for (let i = 0; i < clearCode; i++) dict.set(String(i), i);

  // Bit accumulator
  let bitBuf = 0, bitCount = 0;
  const subBlock = [];
  const blocks = [];

  function writeBits(code, size) {
    bitBuf |= code << bitCount;
    bitCount += size;
    while (bitCount >= 8) {
      subBlock.push(bitBuf & 0xff);
      bitBuf >>= 8;
      bitCount -= 8;
      if (subBlock.length === 255) {
        blocks.push(subBlock.length, ...subBlock);
        subBlock.length = 0;
      }
    }
  }

  // Write min code size
  buf.push(minCodeSize);

  // Clear
  writeBits(clearCode, codeSize);

  let current = String(pixels[0]);
  for (let i = 1; i < pixels.length; i++) {
    const px = String(pixels[i]);
    const combined = current + "," + px;

    if (dict.has(combined)) {
      current = combined;
    } else {
      writeBits(dict.get(current), codeSize);

      if (nextCode < maxDictSize) {
        dict.set(combined, nextCode++);
        if (nextCode > (1 << codeSize) && codeSize < 12) codeSize++;
      } else {
        writeBits(clearCode, codeSize);
        dict = new Map();
        for (let j = 0; j < clearCode; j++) dict.set(String(j), j);
        nextCode = eoiCode + 1;
        codeSize = minCodeSize + 1;
      }
      current = px;
    }
  }

  writeBits(dict.get(current), codeSize);
  writeBits(eoiCode, codeSize);

  // Flush remaining bits
  if (bitCount > 0) subBlock.push(bitBuf & 0xff);
  if (subBlock.length > 0) blocks.push(subBlock.length, ...subBlock);
  blocks.push(0); // block terminator

  for (const b of blocks) buf.push(b);
}

/* ═══════════════════════════════════════════════════════════════
   DEFAULT TEXTURE
   ═══════════════════════════════════════════════════════════════ */

const DEFAULT_IMG = "data:image/jpeg;base64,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";

function loadDefaultTexture(mat) {
  const img = new Image();
  img.onload = () => {
    const tex = new THREE.Texture(img);
    tex.needsUpdate = true;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    mat.uniforms.uTexture.value = tex;
    mat.uniforms.uHasTexture.value = 1.0;
    mat.uniforms.uImageSize.value.set(img.width, img.height);
  };
  img.src = DEFAULT_IMG;
}

/* ═══════════════════════════════════════════════════════════════
   UI
   ═══════════════════════════════════════════════════════════════ */

const thumbCSS = `
  input[type="range"]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:5px;background:#e0e0e0;cursor:pointer;border:none;box-shadow:0 1px 4px rgba(0,0,0,0.5);margin-top:-6px}
  input[type="range"]::-moz-range-thumb{width:20px;height:20px;border-radius:5px;background:#e0e0e0;cursor:pointer;border:none;box-shadow:0 1px 4px rgba(0,0,0,0.5)}
  input[type="range"]::-webkit-slider-runnable-track{height:8px;border-radius:4px;background:#2a2a2a}
  input[type="range"]::-moz-range-track{height:8px;border-radius:4px;background:#2a2a2a}
  :root{--mono:'JetBrains Mono','SF Mono','Fira Code',monospace}
  *::-webkit-scrollbar{width:4px}*::-webkit-scrollbar-track{background:transparent}*::-webkit-scrollbar-thumb{background:#333;border-radius:2px}
`;

function Slider({ label, value, min, max, step, onChange, hint }) {
  return (
    <div style={{ marginBottom: 18 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 6 }}>
        <span style={{ fontSize: 11, fontWeight: 500, letterSpacing: "0.04em", color: "#999", fontFamily: "var(--mono)" }}>{label}</span>
        <span style={{ fontSize: 11, fontVariantNumeric: "tabular-nums", color: "#ccc", fontFamily: "var(--mono)" }}>{value.toFixed(2)}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ width: "100%", appearance: "none", WebkitAppearance: "none", background: "transparent", cursor: "pointer", height: 20 }} />
      {hint && (
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: 3 }}>
          <span style={{ fontSize: 9, color: "#555" }}>{hint[0]}</span>
          {hint[2] && <span style={{ fontSize: 9, color: "#555" }}>{hint[2]}</span>}
          <span style={{ fontSize: 9, color: "#555" }}>{hint[1]}</span>
        </div>
      )}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════
   MAIN APP
   ═══════════════════════════════════════════════════════════════ */

export default function App() {
  const containerRef = useRef(null);
  const materialRef = useRef(null);
  const rendererRef = useRef(null);
  const frameRef = useRef(0);
  const clockRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [imageName, setImageName] = useState(null);

  const [params, setParams] = useState({
    speed: 0.36, spacing: 6.5, thickness: 1.0, distortion: -0.06,
    softness: 1.0, noise: 0.0, glow: 0.0, showBg: true,
  });
  const paramsRef = useRef(params);
  paramsRef.current = params;

  const [exportDuration, setExportDuration] = useState(3);
  const [exportSize, setExportSize] = useState(512);
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState(0);
  const [exportFormat, setExportFormat] = useState(null);

  /* ── Three.js ── */
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: false, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.setClearColor(0x000000, 0);
    el.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const geo = new THREE.PlaneGeometry(2, 2);
    const mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthTest: false,
      uniforms: {
        uTime: { value: 0 }, uSpeed: { value: 0.36 }, uSpacing: { value: 6.5 },
        uThickness: { value: 1.0 }, uDistortion: { value: -0.06 }, uSoftness: { value: 1.0 },
        uNoise: { value: 0.0 }, uGlow: { value: 0.0 }, uShowBg: { value: 1.0 },
        uTexture: { value: null }, uHasTexture: { value: 0.0 },
        uResolution: { value: new THREE.Vector2(el.clientWidth, el.clientHeight) },
        uImageSize: { value: new THREE.Vector2(1, 1) },
      },
    });
    materialRef.current = mat;
    scene.add(new THREE.Mesh(geo, mat));
    rendererRef.current._scene = scene;
    rendererRef.current._camera = camera;

    loadDefaultTexture(mat);

    clockRef.current = new THREE.Clock();
    function animate() {
      frameRef.current = requestAnimationFrame(animate);
      const p = paramsRef.current;
      const u = mat.uniforms;
      u.uTime.value = clockRef.current.getElapsedTime();
      u.uSpeed.value = p.speed; u.uSpacing.value = p.spacing;
      u.uThickness.value = p.thickness; u.uDistortion.value = p.distortion;
      u.uSoftness.value = p.softness; u.uNoise.value = p.noise;
      u.uGlow.value = p.glow; u.uShowBg.value = p.showBg ? 1.0 : 0.0;
      renderer.render(scene, camera);
    }
    animate();

    const ro = new ResizeObserver((entries) => {
      const { width, height } = entries[0].contentRect;
      if (width > 0 && height > 0) { renderer.setSize(width, height); mat.uniforms.uResolution.value.set(width, height); }
    });
    ro.observe(el);
    return () => { cancelAnimationFrame(frameRef.current); ro.disconnect(); renderer.dispose(); geo.dispose(); mat.dispose(); if (el.contains(renderer.domElement)) el.removeChild(renderer.domElement); };
  }, []);

  /* ── Image ── */
  const loadImage = useCallback((file) => {
    if (!file || !materialRef.current) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        const tex = new THREE.Texture(img);
        tex.needsUpdate = true; tex.minFilter = THREE.LinearFilter; tex.magFilter = THREE.LinearFilter;
        const m = materialRef.current;
        if (m.uniforms.uTexture.value) m.uniforms.uTexture.value.dispose();
        m.uniforms.uTexture.value = tex; m.uniforms.uHasTexture.value = 1.0;
        m.uniforms.uImageSize.value.set(img.width, img.height);
        setImageName(file.name);
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }, []);

  const resetImage = useCallback(() => {
    const m = materialRef.current; if (!m) return;
    if (m.uniforms.uTexture.value) m.uniforms.uTexture.value.dispose();
    loadDefaultTexture(m);
    setImageName(null);
  }, []);

  /* ── Helpers ── */
  function setUniforms(mat, p, t) {
    const u = mat.uniforms;
    u.uTime.value = t; u.uSpeed.value = p.speed; u.uSpacing.value = p.spacing;
    u.uThickness.value = p.thickness; u.uDistortion.value = p.distortion;
    u.uSoftness.value = p.softness; u.uNoise.value = p.noise;
    u.uGlow.value = p.glow; u.uShowBg.value = p.showBg ? 1.0 : 0.0;
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  function captureFrame(renderer, scene, camera, size) {
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    const pixels = new Uint8Array(size * size * 4);
    gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    // Flip Y
    const flipped = new Uint8Array(size * size * 4);
    const rowBytes = size * 4;
    for (let row = 0; row < size; row++) {
      const src = (size - 1 - row) * rowBytes;
      const dst = row * rowBytes;
      flipped.set(pixels.subarray(src, src + rowBytes), dst);
    }
    return flipped;
  }

  /* ── Export ── */
  const doExportPng = useCallback(() => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    const size = exportSize;
    const mat = materialRef.current;
    const p = { ...paramsRef.current };
    const t = clockRef.current.getElapsedTime();

    const offCanvas = document.createElement("canvas");
    offCanvas.width = size; offCanvas.height = size;
    const offRenderer = new THREE.WebGLRenderer({ canvas: offCanvas, alpha: true, preserveDrawingBuffer: true });
    offRenderer.setSize(size, size);
    offRenderer.setClearColor(0x000000, p.showBg ? 1 : 0);

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const geo = new THREE.PlaneGeometry(2, 2);
    const expMat = mat.clone();
    expMat.uniforms.uResolution.value = new THREE.Vector2(size, size);
    expMat.uniforms.uTexture = mat.uniforms.uTexture;
    expMat.uniforms.uImageSize.value = mat.uniforms.uImageSize.value.clone();
    expMat.uniforms.uHasTexture.value = mat.uniforms.uHasTexture.value;
    scene.add(new THREE.Mesh(geo, expMat));

    setUniforms(expMat, p, t);
    offRenderer.render(scene, camera);

    offCanvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, "slice-shader.png");
      offRenderer.dispose(); geo.dispose(); expMat.dispose();
    }, "image/png");
  }, [exportSize]);
  const doExport = useCallback(async (format) => {
    const mat = materialRef.current;
    if (!mat || exporting) return;

    setExporting(true); setExportFormat(format); setExportProgress(0);

    const size = exportSize;
    const fps = format === "gif" ? 20 : 60;
    const totalFrames = Math.ceil(exportDuration * fps);
    const dt = 1 / fps;
    const p = { ...paramsRef.current };
    const startTime = clockRef.current.getElapsedTime();

    // Offscreen renderer
    const offCanvas = document.createElement("canvas");
    offCanvas.width = size; offCanvas.height = size;
    const offRenderer = new THREE.WebGLRenderer({ canvas: offCanvas, alpha: true, preserveDrawingBuffer: true });
    offRenderer.setSize(size, size);
    offRenderer.setClearColor(0x000000, p.showBg ? 1 : 0);

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const geo = new THREE.PlaneGeometry(2, 2);
    const expMat = mat.clone();
    expMat.uniforms.uResolution.value = new THREE.Vector2(size, size);
    expMat.uniforms.uTexture = mat.uniforms.uTexture;
    expMat.uniforms.uImageSize.value = mat.uniforms.uImageSize.value.clone();
    expMat.uniforms.uHasTexture.value = mat.uniforms.uHasTexture.value;
    scene.add(new THREE.Mesh(geo, expMat));

    try {
      if (format === "webm") {
        const stream = offCanvas.captureStream(0);
        const recorder = new MediaRecorder(stream, {
          mimeType: MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
            ? "video/webm;codecs=vp9" : "video/webm",
          videoBitsPerSecond: 8_000_000,
        });
        const chunks = [];
        recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
        const done = new Promise((r) => { recorder.onstop = r; });
        recorder.start();

        for (let i = 0; i < totalFrames; i++) {
          setUniforms(expMat, p, startTime + i * dt);
          offRenderer.render(scene, camera);
          const track = stream.getVideoTracks()[0];
          if (track.requestFrame) track.requestFrame();
          setExportProgress(Math.round(((i + 1) / totalFrames) * 100));
          if (i % 4 === 0) await new Promise((r) => setTimeout(r, 0));
        }
        recorder.stop();
        await done;
        downloadBlob(new Blob(chunks, { type: "video/webm" }), "slice-shader.webm");

      } else {
        // GIF — capture all frames, then encode
        const allFrames = [];
        for (let i = 0; i < totalFrames; i++) {
          setUniforms(expMat, p, startTime + i * dt);
          const frame = captureFrame(offRenderer, scene, camera, size);
          allFrames.push(frame);
          setExportProgress(Math.round(((i + 1) / totalFrames) * 70));
          if (i % 3 === 0) await new Promise((r) => setTimeout(r, 0));
        }

        setExportProgress(75);
        await new Promise((r) => setTimeout(r, 0));

        const delayCentiseconds = Math.round(100 / fps);
        const blob = encodeGif(allFrames, size, size, delayCentiseconds);

        setExportProgress(100);
        downloadBlob(blob, "slice-shader.gif");
      }
    } catch (err) {
      console.error("Export error:", err);
    }

    offRenderer.dispose(); geo.dispose(); expMat.dispose();
    setExporting(false); setExportProgress(0); setExportFormat(null);
  }, [exportDuration, exportSize, exporting]);

  const update = (k, v) => { setParams((prev) => ({ ...prev, [k]: v })); };

  useEffect(() => {
    const style = document.createElement("style"); style.textContent = thumbCSS; document.head.appendChild(style);
    const link = document.createElement("link"); link.rel = "stylesheet";
    link.href = "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap";
    document.head.appendChild(link);
    return () => { document.head.removeChild(style); document.head.removeChild(link); };
  }, []);

  const mono = "var(--mono)";
  const sep = { margin: "12px 0", borderTop: "1px solid rgba(255,255,255,0.06)" };
  const secB = "1px solid rgba(255,255,255,0.08)";

  return (
    <div style={{ display: "flex", height: "100vh", overflow: "hidden", background: "#0a0a0a" }}>
      {/* Canvas */}
      <div ref={containerRef} style={{ flex: 1, position: "relative" }}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); const f = e.dataTransfer.files[0]; if (f?.type.startsWith("image/")) loadImage(f); }}
      >
        {dragging && (
          <div style={{ position: "absolute", inset: 0, zIndex: 20, display: "flex", alignItems: "center", justifyContent: "center", background: "rgba(255,255,255,0.04)", border: "2px dashed #555", borderRadius: 8, margin: 8 }}>
            <span style={{ fontSize: 16, fontWeight: 500, color: "#ccc", fontFamily: mono }}>Drop image here</span>
          </div>
        )}
        {exporting && (
          <div style={{ position: "absolute", inset: 0, zIndex: 30, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", background: "rgba(10,10,10,0.85)", gap: 12 }}>
            <div style={{ fontSize: 13, fontWeight: 600, color: "#ccc", fontFamily: mono, letterSpacing: "0.1em", textTransform: "uppercase" }}>
              Exporting {exportFormat?.toUpperCase()}
            </div>
            <div style={{ width: 200, height: 6, borderRadius: 3, background: "#222", overflow: "hidden" }}>
              <div style={{ height: "100%", borderRadius: 3, background: "#fff", transition: "width 0.15s", width: `${exportProgress}%` }} />
            </div>
            <div style={{ fontSize: 11, color: "#888", fontFamily: mono }}>{exportProgress}%</div>
          </div>
        )}
      </div>

      {/* Panel */}
      <div style={{ width: 280, display: "flex", flexDirection: "column", overflowY: "auto", background: "#111", borderLeft: secB, fontFamily: mono }}>
        <div style={{ padding: "18px 16px 12px", borderBottom: secB }}>
          <h1 style={{ fontSize: 11, fontWeight: 600, letterSpacing: "0.12em", textTransform: "uppercase", color: "#888", margin: 0 }}>Slice Shader</h1>
          <p style={{ fontSize: 9, color: "#444", margin: "3px 0 0" }}>Scrolling sawtooth wave · bottom→top</p>
        </div>

        <div style={{ padding: "14px 16px 12px", borderBottom: secB }}>
          <label style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 8, padding: "8px 0", borderRadius: 6, cursor: "pointer", background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.12)", color: "#ccc", fontSize: 11 }}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            Upload Image
            <input type="file" accept="image/*" style={{ display: "none" }} onChange={(e) => { if (e.target.files[0]) loadImage(e.target.files[0]); }} />
          </label>
          {imageName && (
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginTop: 8 }}>
              <span style={{ fontSize: 10, color: "#777", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: 150 }}>{imageName}</span>
              <button onClick={resetImage} style={{ fontSize: 10, padding: "2px 8px", borderRadius: 4, color: "#f87171", background: "rgba(248,113,113,0.08)", border: "1px solid rgba(248,113,113,0.15)", cursor: "pointer", fontFamily: mono }}>✕</button>
            </div>
          )}
        </div>

        <div style={{ padding: "14px 16px 6px", flex: 1 }}>
          <Slider label="Speed" value={params.speed} min={0} max={3} step={0.01} onChange={(v) => update("speed", v)} hint={["Frozen", "Fast"]} />
          <Slider label="Spacing" value={params.spacing} min={2} max={40} step={0.5} onChange={(v) => update("spacing", v)} hint={["Few cuts", "Many cuts"]} />
          <Slider label="Thickness" value={params.thickness} min={0.3} max={1.0} step={0.01} onChange={(v) => update("thickness", v)} hint={["Wide gaps", "No gaps"]} />
          <Slider label="Distortion" value={params.distortion} min={-0.25} max={0.25} step={0.001} onChange={(v) => update("distortion", v)} hint={["← Left", "Right →", "None"]} />
          <div style={sep} />
          <Slider label="Noise Grain" value={params.noise} min={0} max={0.5} step={0.01} onChange={(v) => update("noise", v)} hint={["Clean", "Heavy"]} />
        </div>

        {/* ═══ EXPORT ═══ */}
        <div style={{ padding: "14px 16px", borderTop: secB }}>
          <span style={{ fontSize: 10, fontWeight: 600, letterSpacing: "0.1em", textTransform: "uppercase", color: "#888", display: "block", marginBottom: 10 }}>
            Export
          </span>
          <div style={{ display: "flex", gap: 8, marginBottom: 10 }}>
            <div style={{ flex: 1 }}>
              <label style={{ fontSize: 9, color: "#666", display: "block", marginBottom: 3 }}>Duration (s)</label>
              <input type="number" min={1} max={30} step={0.5} value={exportDuration}
                onChange={(e) => setExportDuration(Math.max(0.5, Math.min(30, parseFloat(e.target.value) || 1)))}
                style={{ width: "100%", padding: "6px 8px", borderRadius: 5, fontSize: 11, fontFamily: mono, background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.1)", color: "#ccc", outline: "none", boxSizing: "border-box" }} />
            </div>
            <div style={{ flex: 1 }}>
              <label style={{ fontSize: 9, color: "#666", display: "block", marginBottom: 3 }}>Size (px)</label>
              <select value={exportSize} onChange={(e) => setExportSize(parseInt(e.target.value))}
                style={{ width: "100%", padding: "6px 8px", borderRadius: 5, fontSize: 11, fontFamily: mono, background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.1)", color: "#ccc", outline: "none", boxSizing: "border-box" }}>
                <option value={256} style={{ background: "#111" }}>256×256</option>
                <option value={512} style={{ background: "#111" }}>512×512</option>
                <option value={720} style={{ background: "#111" }}>720×720</option>
              </select>
            </div>
          </div>
          <div style={{ fontSize: 9, color: "#444", marginBottom: 10 }}>PNG current frame · WebM 60fps · GIF 20fps</div>
          <div style={{ display: "flex", gap: 8 }}>
            <button onClick={doExportPng} disabled={exporting}
              style={{ flex: 1, padding: "8px 0", borderRadius: 6, fontSize: 11, fontWeight: 600, cursor: exporting ? "not-allowed" : "pointer", fontFamily: mono, textAlign: "center", background: exporting ? "rgba(255,255,255,0.02)" : "rgba(255,255,255,0.06)", border: "1px solid rgba(255,255,255,0.12)", color: exporting ? "#444" : "#ccc", transition: "all 0.15s" }}>
              PNG
            </button>
            <button onClick={() => doExport("webm")} disabled={exporting}
              style={{ flex: 1, padding: "8px 0", borderRadius: 6, fontSize: 11, fontWeight: 600, cursor: exporting ? "not-allowed" : "pointer", fontFamily: mono, textAlign: "center", background: exporting ? "rgba(255,255,255,0.02)" : "rgba(255,255,255,0.06)", border: "1px solid rgba(255,255,255,0.12)", color: exporting ? "#444" : "#ccc", transition: "all 0.15s" }}>
              WebM
            </button>
            <button onClick={() => doExport("gif")} disabled={exporting}
              style={{ flex: 1, padding: "8px 0", borderRadius: 6, fontSize: 11, fontWeight: 600, cursor: exporting ? "not-allowed" : "pointer", fontFamily: mono, textAlign: "center", background: exporting ? "rgba(255,255,255,0.02)" : "rgba(255,255,255,0.06)", border: "1px solid rgba(255,255,255,0.12)", color: exporting ? "#444" : "#ccc", transition: "all 0.15s" }}>
              GIF
            </button>
          </div>
          {exporting && (
            <div style={{ marginTop: 8 }}>
              <div style={{ width: "100%", height: 4, borderRadius: 2, background: "#222", overflow: "hidden" }}>
                <div style={{ height: "100%", borderRadius: 2, background: "#fff", transition: "width 0.15s", width: `${exportProgress}%` }} />
              </div>
              <div style={{ fontSize: 9, color: "#666", marginTop: 4, textAlign: "center" }}>{exportFormat?.toUpperCase()} · {exportProgress}%</div>
            </div>
          )}
        </div>

        {/* ═══ BACKGROUND TOGGLE ═══ */}
        <div style={{ padding: "12px 16px", borderTop: secB }}>
          <div
            onClick={() => setParams((prev) => ({ ...prev, showBg: !prev.showBg }))}
            style={{ display: "flex", alignItems: "center", gap: 10, cursor: "pointer", userSelect: "none" }}
          >
            <div style={{ position: "relative", width: 36, height: 20, flexShrink: 0 }}>
              <div style={{ width: 36, height: 20, borderRadius: 10, transition: "background 0.2s", background: params.showBg ? "rgba(255,255,255,0.25)" : "rgba(255,255,255,0.08)" }} />
              <div style={{ position: "absolute", top: 3, left: 3, width: 14, height: 14, borderRadius: 7, transition: "transform 0.2s, background 0.2s", background: params.showBg ? "#e0e0e0" : "#555", transform: params.showBg ? "translateX(16px)" : "translateX(0)" }} />
            </div>
            <span style={{ fontSize: 11, color: "#999" }}>Background</span>
          </div>
        </div>
        <div style={{ padding: "0 16px 10px" }}>
          <p style={{ fontSize: 9, color: "#2a2a2a", margin: 0 }}>GLSL Scrolling Sawtooth · Three.js r128</p>
        </div>
      </div>
    </div>
  );
}
