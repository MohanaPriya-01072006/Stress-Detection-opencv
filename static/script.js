// ── Helpers ─────────────────────────────────────────────────────────────
function pad(n) { return String(n).padStart(2, '0'); }

function formatTime(secs) {
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return pad(m) + ':' + pad(s);
}

// ── Stress helpers ───────────────────────────────────────────────────────
function applyStressClass(el, level) {
    el.classList.remove('stress-low', 'stress-normal', 'stress-high');
    if      (level === 'Low')    el.classList.add('stress-low');
    else if (level === 'Normal') el.classList.add('stress-normal');
    else if (level === 'High')   el.classList.add('stress-high');
}

function stressBarColor(level) {
    if (level === 'Low')    return 'var(--stress-low)';
    if (level === 'Normal') return 'var(--stress-normal)';
    if (level === 'High')   return 'var(--stress-high)';
    return 'rgba(255,255,255,0.2)';
}

// ── Main polling function ────────────────────────────────────────────────
function updateMetrics() {
    fetch('/api/metrics')
        .then(r => r.json())
        .then(data => {
            // Basic metrics
            document.getElementById('val-bpm').textContent     = data.bpm;
            document.getElementById('val-hrv').textContent     = data.hrv;
            document.getElementById('val-emotion').textContent = data.emotion;
            document.getElementById('val-fps').textContent     = data.fps;
            document.getElementById('val-blinks').textContent  = data.blinks ?? 0;
            document.getElementById('val-timer').textContent   = formatTime(data.elapsed ?? 0);

            // Stress percentage + level
            const scoreEl = document.getElementById('val-stress-score');
            const badgeEl = document.getElementById('val-stress');
            const barEl   = document.getElementById('stress-bar');
            const level   = data.stress;
            const score   = data.stress_score;

            scoreEl.textContent = (score !== null && score !== undefined) ? score + '%' : '--';
            badgeEl.textContent = level;

            applyStressClass(scoreEl, level);
            applyStressClass(badgeEl, level);

            barEl.style.width      = (score !== null && score !== undefined) ? score + '%' : '0%';
            barEl.style.background = stressBarColor(level);
        })
        .catch(err => console.error('Error fetching metrics:', err));
}

// Poll every 250 ms
setInterval(updateMetrics, 250);
updateMetrics(); // immediate first call
