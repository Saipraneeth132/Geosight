import { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';

const API_BASE = '';
const DEFAULT_BOUNDS = [
  [16.45, 80.55],
  [16.58, 80.7],
];
const DEFAULT_CENTER = [16.515, 80.625];

const DAMAGE_COLORS = {
  'no-damage': '#2ecc71',
  'minor-damage': '#f1c40f',
  'major-damage': '#e67e22',
  destroyed: '#e74c3c',
  background: '#7f8c8d',
};

function fmtNum(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Number(value).toFixed(digits);
}

function fmtKm2(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return `${Number(value).toFixed(4)} km²`;
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    const msg = data?.detail || data?.message || `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

export default function App() {
  const mapRef = useRef(null);
  const mapElRef = useRef(null);
  const overlayGroupRef = useRef(null);
  const damageLayerRef = useRef(null);
  const imageLayersRef = useRef({});
  const fittedBoundsRef = useRef(null);

  const [health, setHealth] = useState({ status: 'checking', detail: 'Checking backend...' });
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState('sentinel');
  const [preFile, setPreFile] = useState(null);
  const [postFile, setPostFile] = useState(null);
  const [useUpload, setUseUpload] = useState(false);

  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState('');
  const [spectral, setSpectral] = useState(null);
  const [damage, setDamage] = useState(null);

  const [opacity, setOpacity] = useState(0.72);
  const [activeLayers, setActiveLayers] = useState({
    preRgb: true,
    postRgb: true,
    preNdvi: false,
    postNdvi: false,
    preNdwi: false,
    postNdwi: false,
    deltaNdvi: false,
    deltaNdwi: false,
    floodMask: true,
    vegLossMask: true,
    damagePolygons: true,
  });

  const [layerStats, setLayerStats] = useState({});

  const bounds = useMemo(() => {
    return spectral?.result?.bounds || damage?.result?.bounds || DEFAULT_BOUNDS;
  }, [spectral, damage]);

  // Initialize map once.
  useEffect(() => {
    if (mapRef.current || !mapElRef.current) return;

    const map = L.map(mapElRef.current, {
      zoomControl: false,
      preferCanvas: true,
      attributionControl: true,
    }).setView(DEFAULT_CENTER, 12);

    L.control.zoom({ position: 'topright' }).addTo(map);

    L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      {
        attribution:
          'Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community',
        maxZoom: 19,
      }
    ).addTo(map);

    // Optional dark OSM fallback (no key). Enable by swapping the Esri layer above.
    // L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    //   attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    //   maxZoom: 19,
    //   className: 'dark-tiles',
    // }).addTo(map);

    const overlayGroup = L.layerGroup().addTo(map);
    mapRef.current = map;
    overlayGroupRef.current = overlayGroup;

    // Fit default AOI initially.
    map.fitBounds(DEFAULT_BOUNDS, { padding: [20, 20] });

    return () => {
      map.remove();
      mapRef.current = null;
      overlayGroupRef.current = null;
      imageLayersRef.current = {};
      damageLayerRef.current = null;
    };
  }, []);

  // Backend health + samples.
  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const h = await fetchJson(`${API_BASE}/api/health`);
        if (cancelled) return;
        setHealth({ status: h.status || 'ok', detail: 'Backend connected' });
      } catch (err) {
        if (cancelled) return;
        setHealth({ status: 'offline', detail: err.message || 'Backend unavailable' });
      }

      try {
        const s = await fetchJson(`${API_BASE}/api/samples`);
        if (cancelled) return;
        const pairs = Array.isArray(s.pairs) ? s.pairs : [];
        setSamples(pairs);
        if (pairs.length > 0 && !pairs.find((p) => p.id === selectedSample)) {
          setSelectedSample(pairs[0].id);
        }
      } catch {
        if (cancelled) return;
        setSamples([]);
      }
    }

    load();
    const id = setInterval(load, 15000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Fit map when bounds arrive.
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !bounds) return;
    const key = JSON.stringify(bounds);
    if (fittedBoundsRef.current === key) return;
    try {
      map.fitBounds(bounds, { padding: [24, 24], maxZoom: 15 });
      fittedBoundsRef.current = key;
    } catch {
      // ignore invalid bounds
    }
  }, [bounds]);

  // Build/update raster overlays.
  useEffect(() => {
    const overlayGroup = overlayGroupRef.current;
    if (!overlayGroup) return;

    const spectralResult = spectral?.result;
    const damageResult = damage?.result;
    const activeBounds = spectralResult?.bounds || damageResult?.bounds || DEFAULT_BOUNDS;

    const nextDefs = [
      {
        key: 'preRgb',
        label: 'Pre RGB',
        enabled: activeLayers.preRgb,
        dataUrl: spectralResult?.overlays?.pre_rgb_png_base64,
      },
      {
        key: 'postRgb',
        label: 'Post RGB',
        enabled: activeLayers.postRgb,
        dataUrl: spectralResult?.overlays?.post_rgb_png_base64,
      },
      {
        key: 'preNdvi',
        label: 'Pre NDVI',
        enabled: activeLayers.preNdvi,
        dataUrl: spectralResult?.overlays?.pre_ndvi_png_base64,
      },
      {
        key: 'postNdvi',
        label: 'Post NDVI',
        enabled: activeLayers.postNdvi,
        dataUrl: spectralResult?.overlays?.post_ndvi_png_base64,
      },
      {
        key: 'preNdwi',
        label: 'Pre NDWI',
        enabled: activeLayers.preNdwi,
        dataUrl: spectralResult?.overlays?.pre_ndwi_png_base64,
      },
      {
        key: 'postNdwi',
        label: 'Post NDWI',
        enabled: activeLayers.postNdwi,
        dataUrl: spectralResult?.overlays?.post_ndwi_png_base64,
      },
      {
        key: 'deltaNdvi',
        label: 'ΔNDVI',
        enabled: activeLayers.deltaNdvi,
        dataUrl: spectralResult?.overlays?.delta_ndvi_png_base64,
      },
      {
        key: 'deltaNdwi',
        label: 'ΔNDWI',
        enabled: activeLayers.deltaNdwi,
        dataUrl: spectralResult?.overlays?.delta_ndwi_png_base64,
      },
      {
        key: 'floodMask',
        label: 'Flood Mask',
        enabled: activeLayers.floodMask,
        dataUrl: spectralResult?.overlays?.flood_mask_png_base64,
      },
      {
        key: 'vegLossMask',
        label: 'Vegetation Loss',
        enabled: activeLayers.vegLossMask,
        dataUrl: spectralResult?.overlays?.vegetation_loss_mask_png_base64,
      },
      {
        key: 'damageMask',
        label: 'Damage Mask',
        enabled: false, // shown via polygons toggle workflow primarily
        dataUrl: damageResult?.damage_mask_png_base64,
      },
    ];

    const nextStats = {};
    for (const def of nextDefs) {
      nextStats[def.key] = !!def.dataUrl;
      const existing = imageLayersRef.current[def.key];
      if (!def.enabled || !def.dataUrl) {
        if (existing) {
          overlayGroup.removeLayer(existing);
          delete imageLayersRef.current[def.key];
        }
        continue;
      }

      const url = `data:image/png;base64,${def.dataUrl}`;
      if (existing) {
        existing.setOpacity(opacity);
        // If URL/bounds changed (new run), recreate.
        if (existing._url !== url || JSON.stringify(existing.getBounds?.()?._southWest) !== JSON.stringify(activeBounds[0])) {
          overlayGroup.removeLayer(existing);
          const layer = L.imageOverlay(url, activeBounds, { opacity, interactive: false });
          layer._url = url;
          layer.addTo(overlayGroup);
          imageLayersRef.current[def.key] = layer;
        }
      } else {
        const layer = L.imageOverlay(url, activeBounds, { opacity, interactive: false });
        layer._url = url;
        layer.addTo(overlayGroup);
        imageLayersRef.current[def.key] = layer;
      }
    }
    setLayerStats(nextStats);
  }, [spectral, damage, activeLayers, opacity]);

  // Damage GeoJSON polygons.
  useEffect(() => {
    const overlayGroup = overlayGroupRef.current;
    if (!overlayGroup) return;

    if (damageLayerRef.current) {
      overlayGroup.removeLayer(damageLayerRef.current);
      damageLayerRef.current = null;
    }

    const geojson = damage?.result?.geojson;
    if (!activeLayers.damagePolygons || !geojson || !Array.isArray(geojson.features)) return;

    const layer = L.geoJSON(geojson, {
      style: (feature) => {
        const cls = feature?.properties?.class_name || 'background';
        const color = DAMAGE_COLORS[cls] || '#9b59b6';
        return {
          color,
          weight: 1,
          fillColor: color,
          fillOpacity: 0.35,
          opacity: 0.9,
        };
      },
      onEachFeature: (feature, l) => {
        const cls = feature?.properties?.class_name || 'unknown';
        const id = feature?.properties?.class_id ?? '?';
        l.bindPopup(
          `<div style="font-family: 'IBM Plex Sans', sans-serif; font-size: 12px;">
            <strong>Building Damage</strong><br/>
            Class: ${cls}<br/>
            Class ID: ${id}
          </div>`
        );
      },
    });

    layer.addTo(overlayGroup);
    damageLayerRef.current = layer;
  }, [damage, activeLayers.damagePolygons]);

  async function runAnalysis() {
    setError('');
    setIsRunning(true);
    try {
      let spectralResp;
      let damageResp;

      if (useUpload) {
        if (!preFile || !postFile) {
          throw new Error('Select both pre and post files, or switch to a bundled sample.');
        }
        const form1 = new FormData();
        form1.append('pre_file', preFile);
        form1.append('post_file', postFile);
        const form2 = new FormData();
        form2.append('pre_file', preFile);
        form2.append('post_file', postFile);

        [spectralResp, damageResp] = await Promise.all([
          fetchJson(`${API_BASE}/api/analyze/spectral`, { method: 'POST', body: form1 }),
          fetchJson(`${API_BASE}/api/analyze/damage`, { method: 'POST', body: form2 }),
        ]);
      } else {
        const body = new URLSearchParams({ sample_id: selectedSample || 'sentinel' });
        [spectralResp, damageResp] = await Promise.all([
          fetchJson(`${API_BASE}/api/analyze/spectral`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: body.toString(),
          }),
          fetchJson(`${API_BASE}/api/analyze/damage`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: body.toString(),
          }),
        ]);
      }

      setSpectral(spectralResp);
      setDamage(damageResp);
      fittedBoundsRef.current = null; // allow refit for new result
    } catch (err) {
      setError(err.message || 'Analysis failed');
    } finally {
      setIsRunning(false);
    }
  }

  function toggleLayer(key) {
    setActiveLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  }

  const summary = spectral?.result?.summary;
  const indices = spectral?.result?.indices;
  const counts = damage?.result?.per_class_pixel_counts || {};
  const selectedSampleMeta = samples.find((s) => s.id === selectedSample);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">GS</div>
          <div>
            <div className="brand-name">GeoSight</div>
            <div className="brand-sub">Sentinel-2 Flood & Damage Intelligence</div>
          </div>
        </div>

        <div className="controls">
          <div className="control-group">
            <label className="label">Data Source</label>
            <div className="segmented">
              <button
                className={!useUpload ? 'seg active' : 'seg'}
                onClick={() => setUseUpload(false)}
                type="button"
              >
                Bundled Sample
              </button>
              <button
                className={useUpload ? 'seg active' : 'seg'}
                onClick={() => setUseUpload(true)}
                type="button"
              >
                Upload Pair
              </button>
            </div>
          </div>

          {!useUpload ? (
            <div className="control-group">
              <label className="label" htmlFor="sampleSelect">Dataset</label>
              <select
                id="sampleSelect"
                className="select"
                value={selectedSample}
                onChange={(e) => setSelectedSample(e.target.value)}
              >
                {samples.length === 0 && <option value="sentinel">sentinel (bundled)</option>}
                {samples.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.id === 'sentinel' ? 'Vijayawada Sentinel-2 Flood Pair (sentinel)' : `${s.id} (${s.pre} / ${s.post})`}
                  </option>
                ))}
              </select>
              <div className="hint">
                {selectedSampleMeta ? `${selectedSampleMeta.pre} → ${selectedSampleMeta.post}` : 'Uses samples/sentinel_pre.tif & sentinel_post.tif'}
              </div>
            </div>
          ) : (
            <div className="control-group uploads">
              <label className="label">Pre / Post GeoTIFF</label>
              <div className="upload-row">
                <label className="file-input">
                  <span>{preFile ? preFile.name : 'Choose pre-event file'}</span>
                  <input type="file" accept=".tif,.tiff,.png,.jpg,.jpeg" onChange={(e) => setPreFile(e.target.files?.[0] || null)} />
                </label>
                <label className="file-input">
                  <span>{postFile ? postFile.name : 'Choose post-event file'}</span>
                  <input type="file" accept=".tif,.tiff,.png,.jpg,.jpeg" onChange={(e) => setPostFile(e.target.files?.[0] || null)} />
                </label>
              </div>
            </div>
          )}

          <div className="control-group actions">
            <label className="label">Analysis</label>
            <button className="run-btn" onClick={runAnalysis} disabled={isRunning} type="button">
              {isRunning ? 'Running Analysis…' : 'Run Analysis'}
            </button>
            <div className="hint">{isRunning ? 'Processing spectral + ONNX damage inference' : 'Runs spectral + damage pipelines'}</div>
          </div>

          <div className="control-group status-group">
            <label className="label">Backend</label>
            <div className={`status-pill ${health.status === 'ok' ? 'ok' : health.status === 'checking' ? 'checking' : 'offline'}`}>
              <span className="dot" />
              <span className="status-text">{health.status === 'ok' ? 'Online' : health.status === 'checking' ? 'Checking' : 'Offline'}</span>
            </div>
            <div className="hint">{health.detail}</div>
          </div>
        </div>
      </header>

      {error && (
        <div className="error-banner">
          <span className="error-title">Analysis error</span>
          <span>{error}</span>
        </div>
      )}

      <main className="workspace">
        <section className="map-panel">
          <div className="panel-header">
            <div>
              <h2>Vijayawada AOI</h2>
              <p>Dark basemap with georeferenced spectral overlays and damage polygons.</p>
            </div>
            <div className="bounds-chip">
              {bounds ? `Bounds: [${fmtNum(bounds[0][0], 3)}, ${fmtNum(bounds[0][1], 3)}] → [${fmtNum(bounds[1][0], 3)}, ${fmtNum(bounds[1][1], 3)}]` : 'Bounds unavailable'}
            </div>
          </div>

          <div className="map-shell">
            <div ref={mapElRef} className="map" />

            <div className="map-overlay-controls">
              <div className="overlay-card">
                <div className="overlay-card-title">Layer Toggles</div>
                <div className="toggle-grid">
                  {[
                    ['preRgb', 'Pre RGB'],
                    ['postRgb', 'Post RGB'],
                    ['preNdvi', 'Pre NDVI'],
                    ['postNdvi', 'Post NDVI'],
                    ['preNdwi', 'Pre NDWI'],
                    ['postNdwi', 'Post NDWI'],
                    ['deltaNdvi', 'ΔNDVI'],
                    ['deltaNdwi', 'ΔNDWI'],
                    ['floodMask', 'Flood Mask'],
                    ['vegLossMask', 'Veg Loss Mask'],
                    ['damagePolygons', 'Damage Polygons'],
                  ].map(([key, label]) => (
                    <label key={key} className={`toggle ${activeLayers[key] ? 'on' : ''}`}>
                      <input
                        type="checkbox"
                        checked={activeLayers[key]}
                        onChange={() => toggleLayer(key)}
                      />
                      <span className="toggle-indicator" />
                      <span className="toggle-label">{label}</span>
                      {layerStats[key] === false && key !== 'damagePolygons' && <span className="toggle-meta">no data</span>}
                    </label>
                  ))}
                </div>
              </div>

              <div className="overlay-card compact">
                <div className="overlay-card-title row">
                  <span>Overlay Opacity</span>
                  <span className="mono">{Math.round(opacity * 100)}%</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={opacity}
                  onChange={(e) => setOpacity(Number(e.target.value))}
                  className="slider"
                />
                <div className="legend">
                  <div className="legend-title">Damage Legend</div>
                  <div className="legend-items">
                    {Object.entries(DAMAGE_COLORS).filter(([k]) => k !== 'background').map(([k, c]) => (
                      <span key={k} className="legend-item"><span className="swatch" style={{ background: c }} />{k}</span>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        <aside className="sidebar">
          <div className="panel-header">
            <div>
              <h2>Telemetry</h2>
              <p>Quantitative outputs from spectral and ONNX damage analysis.</p>
            </div>
          </div>

          <div className="kpi-grid">
            <div className="kpi-card accent-blue">
              <div className="kpi-label">Flooded Area</div>
              <div className="kpi-value">{fmtKm2(summary?.flooded_area_sq_km)}</div>
              <div className="kpi-meta">{summary ? `${summary.flooded_pixel_count?.toLocaleString()} pixels` : 'Awaiting analysis'}</div>
            </div>
            <div className="kpi-card accent-red">
              <div className="kpi-label">Vegetation Loss</div>
              <div className="kpi-value">{fmtKm2(summary?.vegetation_loss_area_sq_km)}</div>
              <div className="kpi-meta">{summary ? `${summary.vegetation_loss_pixel_count?.toLocaleString()} pixels` : 'Awaiting analysis'}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Mean ΔNDVI</div>
              <div className="kpi-value">{fmtNum(indices?.delta_ndvi?.mean, 4)}</div>
              <div className="kpi-meta">Negative indicates vegetation loss</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Mean ΔNDWI</div>
              <div className="kpi-value">{fmtNum(indices?.delta_ndwi?.mean, 4)}</div>
              <div className="kpi-meta">Positive indicates water gain/flooding</div>
            </div>
            <div className="kpi-card accent-amber">
              <div className="kpi-label">ONNX Inference Latency</div>
              <div className="kpi-value">{damage?.result?.inference_latency_ms != null ? `${fmtNum(damage.result.inference_latency_ms, 2)} ms` : '—'}</div>
              <div className="kpi-meta">{damage?.result?.model_path ? 'damage_unet.onnx (CPU)' : 'Run analysis to measure'}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Pixel Resolution</div>
              <div className="kpi-value">{summary?.pixel_resolution_m ? `${summary.pixel_resolution_m[0]} m` : '10 m'}</div>
              <div className="kpi-meta">{summary?.pixel_area_sq_km ? `${summary.pixel_area_sq_km} km² / pixel` : 'Sentinel-2 L2A reference'}</div>
            </div>
          </div>

            <div className="panel-block">
            <div className="block-header">
              <h3>Building Damage (Pixel Counts)</h3>
              <span className="block-sub">
                {damage?.result?.is_trained
                  ? "Trained Baseline (xView2, mIoU 0.21)"
                  : "Untrained Architecture Demo"}
              </span>
            </div>
            {damage?.result?.is_trained ? (
              <div className="demo-notice trained-notice">
                Trained baseline loaded from weights/damage_unet.onnx with held-out
                evaluation metrics (eval/test_metrics.json).
              </div>
            ) : (
              <div className="demo-notice">
                ⚠ The ONNX damage model uses deterministic seeded (untrained) weights.
                Outputs are placeholder inference for pipeline validation only — not trained
                damage detection. Do not interpret as real building-damage results.
              </div>
            )}
            <div className="damage-list">
              {['background', 'no-damage', 'minor-damage', 'major-damage', 'destroyed'].map((name) => {
                const value = counts[name] ?? null;
                const total = damage?.result?.image_size ? damage.result.image_size[0] * damage.result.image_size[1] : null;
                const pct = value != null && total ? (value / total) * 100 : null;
                return (
                  <div key={name} className="damage-row">
                    <div className="damage-row-top">
                      <div className="damage-name">
                        <span className="swatch" style={{ background: DAMAGE_COLORS[name] || '#888' }} />
                        <span>{name}</span>
                      </div>
                      <div className="damage-value mono">{value != null ? value.toLocaleString() : '—'}</div>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${pct != null ? Math.max(pct, value > 0 ? 1.5 : 0) : 0}%`, background: DAMAGE_COLORS[name] || '#888' }} />
                    </div>
                    <div className="damage-meta">{pct != null ? `${pct.toFixed(2)}% of scene` : 'No result'}</div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="panel-block">
            <div className="block-header">
              <h3>Index Ranges</h3>
              <span className="block-sub">Pre/Post/Delta statistics</span>
            </div>
            <div className="stats-table">
              <div className="stats-head"><span>Index</span><span>Min</span><span>Mean</span><span>Max</span></div>
              {[
                ['Pre NDVI', indices?.pre_ndvi],
                ['Post NDVI', indices?.post_ndvi],
                ['ΔNDVI', indices?.delta_ndvi],
                ['Pre NDWI', indices?.pre_ndwi],
                ['Post NDWI', indices?.post_ndwi],
                ['ΔNDWI', indices?.delta_ndwi],
              ].map(([label, stat]) => (
                <div key={label} className="stats-row">
                  <span>{label}</span>
                  <span className="mono">{fmtNum(stat?.min, 3)}</span>
                  <span className="mono">{fmtNum(stat?.mean, 3)}</span>
                  <span className="mono">{fmtNum(stat?.max, 3)}</span>
                </div>
              ))}
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}
