let slotFiles = {1: null, 2: null, 3: null, 4: null, 5: null};
let isDemoLoaded = false;

function triggerFileInput(slotNum) {
    const input = document.getElementById(`input-slot-${slotNum}`);
    if (input) input.click();
}

function handleFileSelect(event, slotNum) {
    const file = event.target.files[0];
    if (file) {
        slotFiles[slotNum] = file;
        const reader = new FileReader();
        reader.onload = function(e) {
            const preview = document.getElementById(`preview-slot-${slotNum}`);
            const card = document.getElementById(`slot-card-${slotNum}`);
            if (preview && card) {
                preview.src = e.target.result;
                card.classList.add('has-image');
            }
        };
        reader.readAsDataURL(file);
    }
}

// Set up drag and drop
document.addEventListener('DOMContentLoaded', () => {
    for (let i = 1; i <= 5; i++) {
        const card = document.getElementById(`slot-card-${i}`);
        if (!card) continue;

        card.addEventListener('dragover', (e) => {
            e.preventDefault();
            card.classList.add('dragover');
        });

        card.addEventListener('dragleave', () => {
            card.classList.remove('dragover');
        });

        card.addEventListener('drop', (e) => {
            e.preventDefault();
            card.classList.remove('dragover');
            if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                const file = e.dataTransfer.files[0];
                slotFiles[i] = file;
                const reader = new FileReader();
                reader.onload = function(ex) {
                    const preview = document.getElementById(`preview-slot-${i}`);
                    if (preview) {
                        preview.src = ex.target.result;
                        card.classList.add('has-image');
                    }
                };
                reader.readAsDataURL(file);
            }
        });
    }
});

async function loadDemoImages() {
    try {
        const timestamp = Date.now();
        const res = await fetch(`/api/get_demo_images?t=${timestamp}`);
        const data = await res.json();
        if (data.status === 'success' && data.images) {
            data.images.forEach((imgUrl, idx) => {
                const slotNum = idx + 1;
                if (slotNum <= 5) {
                    const preview = document.getElementById(`preview-slot-${slotNum}`);
                    const card = document.getElementById(`slot-card-${slotNum}`);
                    if (preview && card) {
                        preview.src = imgUrl;
                        card.classList.add('has-image');
                    }
                }
            });
            isDemoLoaded = true;
        }
    } catch (err) {
        alert('Could not load demo images: ' + err);
    }
}

function clearAllSlots() {
    slotFiles = {1: null, 2: null, 3: null, 4: null, 5: null};
    isDemoLoaded = false;
    for (let i = 1; i <= 5; i++) {
        const input = document.getElementById(`input-slot-${i}`);
        const preview = document.getElementById(`preview-slot-${i}`);
        const card = document.getElementById(`slot-card-${i}`);
        if (input) input.value = '';
        if (preview) preview.src = '';
        if (card) card.classList.remove('has-image');
    }
    const sec = document.getElementById('results-section');
    const container = document.getElementById('results-container');
    if (sec) sec.style.display = 'none';
    if (container) container.innerHTML = '';
}

function getSelectedEngineMode() {
    const el = document.getElementById('engine-mode-select');
    return el ? el.value : 'auto';
}

async function runAllDiagnostics() {
    const formData = new FormData();
    formData.append('mode', getSelectedEngineMode());
    let hasContent = isDemoLoaded;

    for (let i = 1; i <= 5; i++) {
        if (slotFiles[i]) {
            formData.append(`slot_${i}`, slotFiles[i]);
            hasContent = true;
        }
    }

    if (!hasContent) {
        alert('Please upload images to at least one slot or click "Load 5 Demo Images".');
        return;
    }

    const btn = document.querySelector('.btn-primary');
    if (btn) {
        btn.disabled = true;
        btn.innerHTML = '<span>⏳ Running YOLOv8 Detection...</span>';
    }

    try {
        const timestamp = Date.now();
        const response = await fetch(`/api/predict_slots?t=${timestamp}`, {
            method: 'POST',
            body: formData
        });

        const contentType = response.headers.get('content-type') || '';
        if (!contentType.includes('application/json')) {
            const rawText = await response.text();
            console.error('Non-JSON server response:', rawText);
            alert('Server error: Backend returned a non-JSON response. Check backend terminal logs.');
            return;
        }

        const data = await response.json();
        if (data.status === 'success') {
            displayResults(data.results);
        } else {
            alert('Error running disease detection: ' + data.message);
        }
    } catch (error) {
        alert('Disease detection failed: ' + error);
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '<span>🚀 Run YOLOv8 Disease Detection</span>';
        }
    }
}

function displayResults(results) {
    const section = document.getElementById('results-section');
    const container = document.getElementById('results-container');
    if (!section || !container) return;

    container.innerHTML = '';

    results.forEach((res) => {
        const card = document.createElement('div');
        card.className = 'result-card';

        let badgeHtml = '';
        if (res.disease_count > 0 && res.primary_disease !== 'Healthy') {
            badgeHtml = `<span class="badge-disease">⚠️ ${res.primary_disease}</span>`;
        } else {
            badgeHtml = `<span class="badge-disease" style="background: rgba(46, 204, 113, 0.2); color: #2ecc71; border-color: rgba(46, 204, 113, 0.4);">🌿 Soybean Canopy Leaf</span>`;
        }

        const cacheBuster = `?t=${Date.now()}`;
        const imgUrl = res.output_image_url.includes('?') ? `${res.output_image_url}&cb=${Date.now()}` : `${res.output_image_url}${cacheBuster}`;

        card.innerHTML = `
            <div class="result-header">
                <h3>Image Slot ${res.slot_id} — YOLOv8 Disease & Prescription Output</h3>
                ${badgeHtml}
            </div>
            <div class="result-image-panel" style="text-align: center;">
                <img src="${imgUrl}" alt="YOLOv8 Bounding Box Output Slot ${res.slot_id}" style="max-width: 100%; border-radius: 12px; border: 2px solid rgba(46, 204, 113, 0.3); box-shadow: 0 8px 25px rgba(0, 0, 0, 0.5);">
            </div>
        `;
        container.appendChild(card);
    });

    section.style.display = 'block';
    section.scrollIntoView({ behavior: 'smooth' });
}

let telemetryTimer = null;

function toggleCustomSource() {
    const sel = document.getElementById('drone-source-select');
    const custom = document.getElementById('drone-custom-source');
    if (sel && custom) {
        custom.style.display = sel.value === 'custom' ? 'inline-block' : 'none';
    }
}

function triggerVideoUpload() {
    const inp = document.getElementById('drone-video-file');
    if (inp) inp.click();
}

function handleVideoSelect(event) {
    const file = event.target.files && event.target.files[0];
    if (file) {
        uploadDroneVideoFile(file);
        event.target.value = '';
    }
}

function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// Initialize video drag-and-drop zone & prevent browser from opening dropped files
document.addEventListener('DOMContentLoaded', () => {
    ['dragover', 'drop'].forEach(evtName => {
        window.addEventListener(evtName, (e) => {
            e.preventDefault();
        });
    });

    const dz = document.getElementById('video-dropzone');
    if (!dz) return;

    ['dragenter', 'dragover'].forEach(evtName => {
        dz.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dz.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(evtName => {
        dz.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            if (evtName === 'dragleave' && dz.contains(e.relatedTarget)) return;
            dz.classList.remove('dragover');
        });
    });

    dz.addEventListener('drop', (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (!files || !files.length) return;
        const file = files[0];
        const ext = (file.name.split('.').pop() || '').toLowerCase();
        const allowed = ['mp4', 'avi', 'mov', 'mkv', 'webm', 'm4v'];
        if (!file.type.startsWith('video/') && !allowed.includes(ext)) {
            alert(`Please drop a valid video file (${allowed.map(x => '.' + x).join(', ')}).`);
            return;
        }
        uploadDroneVideoFile(file);
    });

    syncCaptureConfig().then(() => pollDroneTelemetry());
});

function escapeHtml(val) {
    return String(val ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function getCaptureConfigPayload() {
    const intEl = document.getElementById('capture-interval-enable');
    const secEl = document.getElementById('capture-interval-sec');
    const disEl = document.getElementById('capture-disease-enable');
    const secVal = secEl ? parseFloat(secEl.value) : 3.0;
    return {
        interval_enabled: intEl ? !!intEl.checked : false,
        interval_sec: Number.isFinite(secVal) && secVal >= 0.5 ? secVal : 3.0,
        on_disease_enabled: disEl ? !!disEl.checked : true,
    };
}

let lastCaptureRenderKey = '';
let lastCaptureCount = 0;

function updateCaptureStatusPill(count, cfg) {
    const pill = document.getElementById('capture-status-pill');
    if (!pill) return;
    const modes = [];
    if (cfg && cfg.interval_enabled) modes.push(`⏱️ ${cfg.interval_sec}s`);
    if (cfg && cfg.on_disease_enabled) modes.push('🦠 Disease');
    const suffix = modes.length ? ` (${modes.join(' + ')})` : ' (Manual)';
    pill.textContent = `📸 Captures: ${count || 0}${suffix}`;
}

async function syncCaptureConfig() {
    try {
        const cfg = getCaptureConfigPayload();
        await fetch('/api/drone/capture/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(cfg),
        });
        updateCaptureStatusPill(lastCaptureCount, cfg);
    } catch (e) {}
}

async function connectWebcam() {
    const sel = document.getElementById('drone-source-select');
    if (sel) sel.value = '0';
    toggleCustomSource();
    await startDroneStream();
}

async function captureManualSnapshot() {
    try {
        const res = await fetch('/api/drone/capture/snapshot', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ trigger: 'Manual' }),
        });
        const data = await res.json();
        if (!res.ok || data.status !== 'success') {
            alert(data.message || 'Start the webcam or video stream first to capture a snapshot.');
            return;
        }
        await pollDroneTelemetry();
    } catch (err) {
        alert('Snapshot capture failed: ' + err);
    }
}

async function clearCaptureReport() {
    try {
        await fetch('/api/drone/capture/clear', { method: 'POST' });
        lastCaptureRenderKey = '';
        lastCaptureCount = 0;
        const sec = document.getElementById('capture-report-section');
        if (sec) sec.style.display = 'none';
        updateCaptureStatusPill(0, getCaptureConfigPayload());
    } catch (err) {
        alert('Could not clear capture report: ' + err);
    }
}

function uploadDroneVideoFile(file) {
    const titleEl = document.getElementById('video-dropzone-title');
    const subEl = document.getElementById('video-dropzone-subtitle');
    const progWrap = document.getElementById('video-upload-progress');
    const progFill = document.getElementById('video-progress-fill');
    const progLabel = document.getElementById('video-progress-label');

    const startBtn = document.getElementById('btn-drone-start');
    const stopBtn = document.getElementById('btn-drone-stop');
    const replayBtn = document.getElementById('btn-drone-replay');
    const bodyEl = document.getElementById('drone-stream-body');
    const feedEl = document.getElementById('drone-feed');
    const dlBar = document.getElementById('video-download-bar');

    if (titleEl) titleEl.textContent = `🎬 ${file.name} (${formatBytes(file.size)})`;
    if (subEl) subEl.textContent = 'Uploading & preparing Option A 2-Stage disease detector...';
    if (progWrap) progWrap.style.display = 'block';
    if (progFill) progFill.style.width = '0%';
    if (progLabel) progLabel.textContent = 'Uploading: 0%';
    if (dlBar) dlBar.style.display = 'none';
    if (replayBtn) replayBtn.style.display = 'none';

    const formData = new FormData();
    formData.append('video', file);
    formData.append('mode', getSelectedEngineMode());
    syncCaptureConfig();

    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/drone/upload_video?t=${Date.now()}`, true);

    xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
            const pct = Math.round((e.loaded / e.total) * 100);
            if (progFill) progFill.style.width = `${pct}%`;
            if (progLabel) progLabel.textContent = pct < 100 ? `Uploading: ${pct}%` : 'Starting AI Video Detection...';
        }
    };

    xhr.onload = () => {
        let data = {};
        try {
            data = JSON.parse(xhr.responseText);
        } catch (err) {
            if (progWrap) progWrap.style.display = 'none';
            alert('Server returned an unexpected response while uploading video.');
            return;
        }
        if (xhr.status >= 400 || data.status !== 'success') {
            if (progWrap) progWrap.style.display = 'none';
            if (subEl) subEl.textContent = 'Upload failed. Drag & drop another video or click to browse.';
            alert('Video upload failed: ' + (data.message || 'Unknown error'));
            return;
        }

        if (progFill) progFill.style.width = '100%';
        if (progLabel) progLabel.textContent = `✅ Uploaded (${data.total_frames} frames) — Running Live Detection`;
        if (subEl) subEl.textContent = 'Drop another video here anytime to run a new detection';
        if (startBtn) startBtn.style.display = 'none';
        if (stopBtn) stopBtn.style.display = 'inline-block';
        if (bodyEl) bodyEl.style.display = 'grid';
        if (feedEl) feedEl.src = `/api/drone/video_feed?t=${Date.now()}`;

        if (telemetryTimer) clearInterval(telemetryTimer);
        telemetryTimer = setInterval(pollDroneTelemetry, 600);
    };

    xhr.onerror = () => {
        if (progWrap) progWrap.style.display = 'none';
        alert('Network error while uploading video. Please verify python app.py is running.');
    };

    xhr.send(formData);
}

async function replayDroneVideo() {
    const startBtn = document.getElementById('btn-drone-start');
    const stopBtn = document.getElementById('btn-drone-stop');
    const replayBtn = document.getElementById('btn-drone-replay');
    const feedEl = document.getElementById('drone-feed');
    const dlBar = document.getElementById('video-download-bar');

    try {
        const res = await fetch('/api/drone/replay', { method: 'POST' });
        const data = await res.json();
        if (data.status !== 'success') {
            alert(data.message);
            return;
        }
        if (dlBar) dlBar.style.display = 'none';
        if (replayBtn) replayBtn.style.display = 'none';
        if (startBtn) startBtn.style.display = 'none';
        if (stopBtn) stopBtn.style.display = 'inline-block';
        if (feedEl) feedEl.src = `/api/drone/video_feed?t=${Date.now()}`;
        if (telemetryTimer) clearInterval(telemetryTimer);
        telemetryTimer = setInterval(pollDroneTelemetry, 600);
    } catch (err) {
        alert('Replay failed: ' + err);
    }
}

async function startDroneStream() {
    const sel = document.getElementById('drone-source-select');
    const custom = document.getElementById('drone-custom-source');
    let source = sel ? sel.value : 'demo';
    if (source === 'custom') {
        source = custom ? custom.value.trim() : '';
    }

    const startBtn = document.getElementById('btn-drone-start');
    const stopBtn = document.getElementById('btn-drone-stop');
    const replayBtn = document.getElementById('btn-drone-replay');
    const bodyEl = document.getElementById('drone-stream-body');
    const feedEl = document.getElementById('drone-feed');
    const dlBar = document.getElementById('video-download-bar');

    try {
        const capCfg = getCaptureConfigPayload();
        const res = await fetch('/api/drone/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                source,
                mode: getSelectedEngineMode(),
                capture_config: capCfg,
            })
        });
        const data = await res.json();
        if (!res.ok || data.status !== 'success') {
            alert('Could not start webcam / drone stream: ' + (data.message || 'Unknown error'));
            return;
        }
        if (dlBar) dlBar.style.display = 'none';
        if (replayBtn) replayBtn.style.display = 'none';
        if (startBtn) startBtn.style.display = 'none';
        if (stopBtn) stopBtn.style.display = 'inline-block';
        if (bodyEl) bodyEl.style.display = 'grid';
        if (feedEl) feedEl.src = `/api/drone/video_feed?t=${Date.now()}`;

        if (telemetryTimer) clearInterval(telemetryTimer);
        telemetryTimer = setInterval(pollDroneTelemetry, 800);
    } catch (err) {
        alert('Failed to start drone stream: ' + err);
    }
}

async function stopDroneStream() {
    if (telemetryTimer) {
        clearInterval(telemetryTimer);
        telemetryTimer = null;
    }
    const startBtn = document.getElementById('btn-drone-start');
    const stopBtn = document.getElementById('btn-drone-stop');
    const feedEl = document.getElementById('drone-feed');
    try {
        await fetch('/api/drone/stop', { method: 'POST' });
    } catch (e) {}
    if (feedEl) feedEl.src = '';
    if (startBtn) startBtn.style.display = 'inline-block';
    if (stopBtn) stopBtn.style.display = 'none';
    await pollDroneTelemetry();
}

async function pollDroneTelemetry() {
    try {
        const res = await fetch(`/api/drone/telemetry?t=${Date.now()}`);
        const data = await res.json();
        if (data.status !== 'success') return;
        const t = data.telemetry;
        const metricsEl = document.getElementById('drone-metrics');
        const alertsEl = document.getElementById('drone-alerts');
        const startBtn = document.getElementById('btn-drone-start');
        const stopBtn = document.getElementById('btn-drone-stop');
        const replayBtn = document.getElementById('btn-drone-replay');
        const dlBar = document.getElementById('video-download-bar');
        const dlLink = document.getElementById('video-download-link');

        if (metricsEl) {
            const frameProgress = t.total_frames > 0 ? `${t.frames_processed} / ${t.total_frames}` : `${t.frames_processed}`;
            const statusText = t.completed ? '✅ Completed' : (t.running ? '🟢 Live' : '⏸ Stopped');
            metricsEl.innerHTML = `
                <div><strong>Status:</strong> ${statusText}</div>
                <div><strong>Source:</strong> ${t.source || '--'}</div>
                <div><strong>Frames:</strong> ${frameProgress}</div>
                <div><strong>Throughput:</strong> ${t.fps} FPS (${t.total_ms} ms/frame)</div>
                <div><strong>Breakdown:</strong> Stage 1 ${t.stage1_ms} ms | Stage 2 ${t.stage2_ms} ms</div>
                <div><strong>Active Tracks:</strong> ${t.active_tracks}</div>
            `;
        }

        if (t.completed && !t.running) {
            if (telemetryTimer) {
                clearInterval(telemetryTimer);
                telemetryTimer = null;
            }
            if (startBtn) startBtn.style.display = 'inline-block';
            if (stopBtn) stopBtn.style.display = 'none';
            if (replayBtn) replayBtn.style.display = 'inline-block';
            if (t.annotated_video_url && dlBar && dlLink) {
                dlLink.href = `${t.annotated_video_url}?t=${Date.now()}`;
                dlBar.style.display = 'block';
            }
        }

        if (alertsEl) {
            let html = '';
            if (t.disease_summary && t.disease_summary.length > 0) {
                html += t.disease_summary.map(s => `
                    <div style="padding: 0.5rem; margin-bottom: 0.5rem; border-radius: 8px; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3);">
                        <div><strong>🌿 ${s.disease}</strong> (${s.detections} hits, max ${s.max_conf}%)</div>
                        <div style="color: #2ecc71;">Rx: ${s.pesticide} — ${s.dosage}</div>
                    </div>
                `).join('');
            }
            if (t.alerts && t.alerts.length > 0) {
                html += t.alerts.map(a => `
                    <div style="padding: 0.5rem; margin-bottom: 0.5rem; border-radius: 8px; background: rgba(243, 156, 18, 0.12); border: 1px solid rgba(243, 156, 18, 0.3);">
                        <div><strong>[${a.timestamp}] Track #${a.track_id}: ${a.disease}</strong> (${a.confidence}%)</div>
                        <div style="color: #f39c12;">Spray: ${a.pesticide} — ${a.dosage}</div>
                    </div>
                `).join('');
            }
            alertsEl.innerHTML = html || '<span style="color: var(--text-muted);">Waiting for confirmed disease tracks...</span>';
        }

        renderCaptureReport(t);
    } catch (e) {}
}

function renderCaptureReport(t) {
    const count = t.capture_count || 0;
    lastCaptureCount = count;
    updateCaptureStatusPill(count, t.capture_config || getCaptureConfigPayload());

    const sectionEl = document.getElementById('capture-report-section');
    const metaEl = document.getElementById('capture-report-meta');
    const kpiEl = document.getElementById('capture-kpi-grid');
    const breakEl = document.getElementById('capture-breakdown-wrap');
    const galleryEl = document.getElementById('capture-gallery');
    if (!sectionEl || !kpiEl || !breakEl || !galleryEl) return;

    if (count === 0) {
        sectionEl.style.display = 'none';
        lastCaptureRenderKey = '';
        return;
    }

    sectionEl.style.display = 'block';
    const latestId = (t.latest_captures && t.latest_captures.length) ? t.latest_captures[0].capture_id : 0;
    const renderKey = `${count}:${latestId}`;
    if (renderKey === lastCaptureRenderKey) return;
    lastCaptureRenderKey = renderKey;

    const sum = t.capture_summary || {};
    if (metaEl) {
        metaEl.textContent = `Source: ${t.source || 'Webcam / Live Stream'} | Showing latest ${(t.latest_captures || []).length} of ${count} captured diagnostic frame(s)`;
    }

    kpiEl.innerHTML = `
        <div class="capture-kpi-card">
            <div class="kpi-label">Total Captures</div>
            <div class="kpi-value">${sum.total_captures ?? count}</div>
        </div>
        <div class="capture-kpi-card">
            <div class="kpi-label">Infected Frames</div>
            <div class="kpi-value" style="color: #ff8b7b;">${sum.infected_captures ?? 0}</div>
        </div>
        <div class="capture-kpi-card">
            <div class="kpi-label">Healthy Frames</div>
            <div class="kpi-value" style="color: #5eead4;">${sum.healthy_captures ?? 0}</div>
        </div>
        <div class="capture-kpi-card">
            <div class="kpi-label">Unique Diseases</div>
            <div class="kpi-value" style="color: #fbbf24;">${sum.unique_disease_count ?? 0}</div>
        </div>
    `;

    const breakdown = sum.disease_breakdown || [];
    if (breakdown.length > 0) {
        const rows = breakdown.map(b => {
            const rec = b.recommendation || {};
            return `
                <tr>
                    <td><strong>${escapeHtml(b.disease)}</strong></td>
                    <td>${b.capture_count}</td>
                    <td>${b.max_confidence}%</td>
                    <td>${escapeHtml(rec.recommended_pesticide || 'N/A')}</td>
                    <td>${escapeHtml(rec.active_ingredient || 'N/A')}</td>
                    <td>${escapeHtml(rec.dosage_per_ha || 'N/A')}</td>
                    <td>${escapeHtml(rec.application_notes || '')}</td>
                </tr>
            `;
        }).join('');
        breakEl.innerHTML = `
            <table class="capture-breakdown-table">
                <thead>
                    <tr>
                        <th>Detected Disease</th>
                        <th>Captures</th>
                        <th>Peak Conf.</th>
                        <th>Recommended Treatment</th>
                        <th>Active Ingredient</th>
                        <th>Dosage / ha</th>
                        <th>Field Notes</th>
                    </tr>
                </thead>
                <tbody>${rows}</tbody>
            </table>
        `;
    } else {
        breakEl.innerHTML = `
            <div style="padding: 0.75rem 1rem; border-radius: 10px; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); color: #6ee7b7; font-size: 0.9rem;">
                ✅ All captured frames are Healthy — no disease intervention required.
            </div>
        `;
    }

    const caps = t.latest_captures || [];
    galleryEl.innerHTML = caps.map(c => {
        const isHealthy = c.primary_disease === 'Healthy';
        const badgeCls = isHealthy ? 'capture-badge-healthy' : 'capture-badge-infected';
        const rec = c.recommendation || {};
        return `
            <div class="capture-snapshot-card">
                <div class="capture-snapshot-top">
                    <span><strong>#${c.capture_id}</strong> &bull; ${escapeHtml(c.timestamp)}</span>
                    <span class="capture-badge ${badgeCls}">${escapeHtml(c.primary_disease)}</span>
                    <span style="color: var(--text-muted); font-size: 0.78rem;">⚡ ${escapeHtml(c.trigger)}</span>
                </div>
                <a href="${escapeHtml(c.report_image_url)}" target="_blank" title="Open full 2-panel diagnostic snapshot">
                    <img src="${escapeHtml(c.report_image_url)}?v=${c.capture_id}" alt="Capture #${c.capture_id} - ${escapeHtml(c.primary_disease)}">
                </a>
                <div style="margin-top: 0.5rem; font-size: 0.8rem; color: #cbd5e1;">
                    <strong>Rx:</strong> ${escapeHtml(rec.recommended_pesticide || 'None')} (${escapeHtml(rec.dosage_per_ha || '0')} / ha)
                </div>
            </div>
        `;
    }).join('');
}
