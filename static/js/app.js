/**
 * AI Healthcare Diagnosis Assistant — Frontend JavaScript
 * Handles: symptom autocomplete, voice input, AJAX prediction, UI animations
 */

// ═══════════════════════════════════════════════════════════════════════════════
// STATE
// ═══════════════════════════════════════════════════════════════════════════════
const state = {
    allSymptoms: [],
    selectedSymptoms: [],
    isListening: false,
    recognition: null,
    voiceLang: 'en-IN',  // 'en-IN' or 'hi-IN'
};

// ═══════════════════════════════════════════════════════════════════════════════
// HINDI → ENGLISH SYMPTOM MAPPING — loaded from hindi_map.js
// ═══════════════════════════════════════════════════════════════════════════════
// HINDI_TO_ENGLISH is defined in static/js/hindi_map.js (loaded before this file)

// ═══════════════════════════════════════════════════════════════════════════════
// INITIALIZATION
// ═══════════════════════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', async () => {
    await loadSymptoms();
    initSearch();
    initVoice();
    initNavigation();
});

async function loadSymptoms() {
    try {
        const res = await fetch('/api/symptoms');
        const data = await res.json();
        if (data.symptoms) {
            state.allSymptoms = data.symptoms;
            console.log(`Loaded ${data.count} symptoms`);
        }
    } catch (err) {
        console.warn('Could not load symptoms:', err);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// SEARCH & AUTOCOMPLETE
// ═══════════════════════════════════════════════════════════════════════════════
function initSearch() {
    const input = document.getElementById('symptom-search');
    const dropdown = document.getElementById('autocomplete-list');
    if (!input || !dropdown) return;

    let activeIndex = -1;

    input.addEventListener('input', () => {
        const query = input.value.trim().toLowerCase();
        if (query.length < 1) {
            dropdown.classList.remove('show');
            return;
        }

        const matches = state.allSymptoms.filter(s =>
            s.toLowerCase().includes(query) &&
            !state.selectedSymptoms.includes(s)
        ).slice(0, 10);

        if (matches.length === 0) {
            dropdown.classList.remove('show');
            return;
        }

        dropdown.innerHTML = matches.map((s, i) =>
            `<div class="autocomplete-item" data-symptom="${s}" data-index="${i}">${highlightMatch(s, query)}</div>`
        ).join('');

        dropdown.classList.add('show');
        activeIndex = -1;

        dropdown.querySelectorAll('.autocomplete-item').forEach(item => {
            item.addEventListener('click', () => {
                addSymptom(item.dataset.symptom);
                input.value = '';
                dropdown.classList.remove('show');
            });
        });
    });

    // Keyboard navigation
    input.addEventListener('keydown', (e) => {
        const items = dropdown.querySelectorAll('.autocomplete-item');
        if (!items.length) return;

        if (e.key === 'ArrowDown') {
            e.preventDefault();
            activeIndex = Math.min(activeIndex + 1, items.length - 1);
            updateActive(items, activeIndex);
        } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            activeIndex = Math.max(activeIndex - 1, 0);
            updateActive(items, activeIndex);
        } else if (e.key === 'Enter') {
            e.preventDefault();
            if (activeIndex >= 0 && items[activeIndex]) {
                addSymptom(items[activeIndex].dataset.symptom);
                input.value = '';
                dropdown.classList.remove('show');
            }
        } else if (e.key === 'Escape') {
            dropdown.classList.remove('show');
        }
    });

    // Close dropdown on outside click
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.search-container')) {
            dropdown.classList.remove('show');
        }
    });
}

function highlightMatch(text, query) {
    const idx = text.toLowerCase().indexOf(query);
    if (idx === -1) return text;
    return text.substring(0, idx) +
        `<strong style="color: var(--accent-3)">${text.substring(idx, idx + query.length)}</strong>` +
        text.substring(idx + query.length);
}

function updateActive(items, index) {
    items.forEach(i => i.classList.remove('active'));
    if (items[index]) items[index].classList.add('active');
}

// ═══════════════════════════════════════════════════════════════════════════════
// SYMPTOM CHIPS
// ═══════════════════════════════════════════════════════════════════════════════
function addSymptom(symptom) {
    if (state.selectedSymptoms.includes(symptom)) return;
    state.selectedSymptoms.push(symptom);
    renderChips();
    updatePredictButton();
}

function removeSymptom(symptom) {
    state.selectedSymptoms = state.selectedSymptoms.filter(s => s !== symptom);
    renderChips();
    updatePredictButton();
}

function renderChips() {
    const container = document.getElementById('chip-container');
    if (!container) return;

    if (state.selectedSymptoms.length === 0) {
        container.innerHTML = '<span style="color: var(--text-muted); font-size: 0.85rem;">No symptoms selected yet</span>';
        return;
    }

    container.innerHTML = state.selectedSymptoms.map(s =>
        `<span class="chip">
            ${s}
            <span class="remove" onclick="removeSymptom('${s.replace(/'/g, "\\'")}')">&times;</span>
        </span>`
    ).join('');
}

function clearAllSymptoms() {
    state.selectedSymptoms = [];
    renderChips();
    updatePredictButton();
    hideResults();
    const input = document.getElementById('symptom-search');
    if (input) input.value = '';
}

function updatePredictButton() {
    const btn = document.getElementById('predict-btn');
    if (btn) btn.disabled = state.selectedSymptoms.length === 0;
}

// ═══════════════════════════════════════════════════════════════════════════════
// VOICE INPUT — Web Speech API
// ═══════════════════════════════════════════════════════════════════════════════
function initVoice() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        const btn = document.getElementById('voice-btn');
        if (btn) {
            btn.title = 'Voice input not supported in this browser';
            btn.style.opacity = '0.5';
        }
        return;
    }

    state.recognition = new SpeechRecognition();
    state.recognition.continuous = false;
    state.recognition.interimResults = false;
    state.recognition.lang = state.voiceLang;

    state.recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        console.log(`Voice input (${state.voiceLang}):`, transcript);
        processVoiceInput(transcript);
    };

    state.recognition.onerror = (event) => {
        console.error('Speech error:', event.error);
        stopListening();
        if (event.error === 'not-allowed') {
            alert('Microphone access denied. Please allow microphone access in browser settings.');
        }
    };

    state.recognition.onend = () => {
        stopListening();
    };
}

function setVoiceLanguage(lang) {
    state.voiceLang = lang;
    if (state.recognition) {
        state.recognition.lang = lang;
    }
    // Update toggle buttons
    document.querySelectorAll('.lang-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.lang === lang);
    });
    // Update voice button label
    const voiceBtn = document.getElementById('voice-btn');
    if (voiceBtn && !state.isListening) {
        voiceBtn.innerHTML = lang === 'hi-IN' ? '🎤 हिंदी में बोलें' : '🎤 Voice Input';
    }
    console.log('Voice language set to:', lang);
}

function toggleVoice() {
    if (state.isListening) {
        stopListening();
    } else {
        startListening();
    }
}

function startListening() {
    if (!state.recognition) {
        alert('Voice input is not supported in this browser. Please use Chrome or Edge.');
        return;
    }
    // Re-apply language in case it changed since init
    state.recognition.lang = state.voiceLang;
    state.isListening = true;
    const btn = document.getElementById('voice-btn');
    if (btn) {
        btn.classList.add('listening');
        const langLabel = state.voiceLang === 'hi-IN' ? 'हिंदी सुन रहा है...' : 'Listening...';
        btn.innerHTML = `🔴 ${langLabel} Click to stop`;
    }
    try {
        state.recognition.start();
    } catch (e) {
        console.error('Failed to start recognition:', e);
        stopListening();
    }
}

function stopListening() {
    state.isListening = false;
    const btn = document.getElementById('voice-btn');
    if (btn) {
        btn.classList.remove('listening');
        btn.innerHTML = state.voiceLang === 'hi-IN' ? '🎤 हिंदी में बोलें' : '🎤 Voice Input';
    }
    if (state.recognition) {
        try { state.recognition.stop(); } catch (e) { /* ignore */ }
    }
}

function processVoiceInput(transcript) {
    const raw = transcript.trim();
    const lower = raw.toLowerCase();
    let matched = 0;
    const usedPhrases = new Set();

    // ─── STEP 1: Hindi translation ──────────────────────────────────
    // If voice language is Hindi OR transcript contains Devanagari characters,
    // translate Hindi words/phrases to English symptom names first
    const isHindi = state.voiceLang === 'hi-IN' || /[\u0900-\u097F]/.test(raw);

    if (isHindi) {
        console.log('Processing Hindi input:', raw);

        // Try multi-word Hindi phrases first (longest match wins)
        const hindiKeys = Object.keys(HINDI_TO_ENGLISH).sort((a, b) => b.length - a.length);
        let remaining = raw;

        for (const hindiPhrase of hindiKeys) {
            if (remaining.includes(hindiPhrase)) {
                const englishSymptom = HINDI_TO_ENGLISH[hindiPhrase];
                const displayName = englishSymptom.replace(/_/g, ' ');

                // Find matching symptom in our database
                const symptomMatch = state.allSymptoms.find(s =>
                    s.toLowerCase() === displayName ||
                    s.toLowerCase().replace(/ /g, '_') === englishSymptom
                );

                if (symptomMatch && !state.selectedSymptoms.includes(symptomMatch)) {
                    addSymptom(symptomMatch);
                    matched++;
                    usedPhrases.add(hindiPhrase);
                    console.log(`  Hindi matched: "${hindiPhrase}" → ${symptomMatch}`);
                }

                // Remove matched phrase to avoid double-matching
                remaining = remaining.replace(hindiPhrase, ' ');
            }
        }

        // If Hindi matching found results, show success and return
        if (matched > 0) {
            showVoiceSuccess(matched, raw, true);
            return;
        }
    }

    // ─── STEP 2: English matching (existing logic) ──────────────────
    const words = lower.replace(/[,;.!?]/g, ' ').split(/\s+/);

    // Try multi-word matches first (2-3 words)
    for (let len = 3; len >= 1; len--) {
        for (let i = 0; i <= words.length - len; i++) {
            const phrase = words.slice(i, i + len).join(' ');
            const match = state.allSymptoms.find(s =>
                s.toLowerCase() === phrase ||
                s.toLowerCase().replace(/_/g, ' ') === phrase
            );
            if (match && !state.selectedSymptoms.includes(match)) {
                addSymptom(match);
                matched++;
            }
        }
    }

    // Fuzzy fallback: partial match
    if (matched === 0) {
        for (const word of words) {
            if (word.length < 3) continue;
            const fuzzy = state.allSymptoms.find(s =>
                s.toLowerCase().includes(word) && !state.selectedSymptoms.includes(s)
            );
            if (fuzzy) {
                addSymptom(fuzzy);
                matched++;
            }
        }
    }

    // ─── STEP 3: Feedback ───────────────────────────────────────────
    if (matched > 0) {
        showVoiceSuccess(matched, raw, false);
    } else {
        const info = document.getElementById('voice-info');
        if (info) {
            const hindiHint = isHindi
                ? 'कोई लक्षण नहीं मिला। "बुखार", "सिरदर्द", "खांसी" जैसे शब्द बोलें।'
                : `No symptoms matched from: "${raw}". Try saying specific symptoms like "fever", "headache", "cough".`;
            info.innerHTML = `⚠️ ${hindiHint}`;
            info.classList.remove('hidden');
            setTimeout(() => info.classList.add('hidden'), 6000);
        }
    }
}

function showVoiceSuccess(count, transcript, isHindi) {
    const info = document.getElementById('voice-info');
    if (info) {
        const msg = isHindi
            ? `✅ ${count} लक्षण पहचाने गए: "${transcript}"`
            : `✅ ${count} symptom(s) matched from: "${transcript}"`;
        info.innerHTML = msg;
        info.style.borderColor = 'rgba(16, 185, 129, 0.3)';
        info.style.background = 'rgba(16, 185, 129, 0.1)';
        info.style.color = '#6ee7b7';
        info.classList.remove('hidden');
        setTimeout(() => {
            info.classList.add('hidden');
            info.style.borderColor = '';
            info.style.background = '';
            info.style.color = '';
        }, 4000);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// PREDICTION
// ═══════════════════════════════════════════════════════════════════════════════
async function predict() {
    if (state.selectedSymptoms.length === 0) return;

    const btn = document.getElementById('predict-btn');
    btn.classList.add('loading');
    btn.disabled = true;

    try {
        const symptoms = state.selectedSymptoms.map(s =>
            s.toLowerCase().replace(/ /g, '_')
        );

        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ symptoms })
        });

        const data = await res.json();

        if (data.error) {
            showError(data.error);
        } else {
            showResults(data);
        }
    } catch (err) {
        showError('Failed to connect to server. Please try again.');
    } finally {
        btn.classList.remove('loading');
        btn.disabled = false;
    }
}

function showResults(data) {
    const section = document.getElementById('results-section');
    const container = document.getElementById('results-container');
    if (!section || !container) return;

    let html = '';

    // Matched/unmatched info
    if (data.unmatched_symptoms && data.unmatched_symptoms.length > 0) {
        html += `<div class="info-message mb-2">
            ℹ️ ${data.unmatched_symptoms.length} symptom(s) not recognized: ${data.unmatched_symptoms.join(', ')}
        </div>`;
    }

    // Prediction cards
    data.predictions.forEach((pred, index) => {
        const rankColors = ['var(--accent-3)', 'var(--accent-2)', 'var(--accent-5)'];
        const color = rankColors[index] || 'var(--text-secondary)';

        html += `
        <div class="glass-card result-card" style="animation-delay: ${index * 0.15}s; border-left: 3px solid ${color}">
            <div class="confidence-text">
                <span style="color: ${color}; font-weight: 600;">#${index + 1} Prediction</span>
                <span>${pred.confidence}% confidence</span>
            </div>
            <div class="disease-name" style="color: ${color}">${pred.disease}</div>
            <div class="confidence-bar">
                <div class="fill" style="width: ${pred.confidence}%; background: ${color}"></div>
            </div>
            <p class="description">${pred.description || 'No description available.'}</p>
            ${pred.precautions && pred.precautions.length > 0 ? `
                <h4 style="font-size: 0.9rem; margin-bottom: 0.5rem; color: var(--accent-4);">Recommended Precautions:</h4>
                <ul class="precaution-list">
                    ${pred.precautions.map(p => `<li>${p}</li>`).join('')}
                </ul>
            ` : ''}
        </div>`;
    });

    // Doctor CTA
    html += `
    <div class="text-center mt-3">
        <a class="doctor-cta" href="#" onclick="return false;">
            🏥 Please consult a qualified healthcare professional for proper diagnosis
        </a>
    </div>`;

    container.innerHTML = html;
    section.classList.add('show');
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Animate confidence bars
    setTimeout(() => {
        container.querySelectorAll('.fill').forEach(bar => {
            bar.style.transition = 'width 1s ease';
        });
    }, 100);
}

function showError(message) {
    const section = document.getElementById('results-section');
    const container = document.getElementById('results-container');
    if (!section || !container) return;

    container.innerHTML = `<div class="error-message">⚠️ ${message}</div>`;
    section.classList.add('show');
}

function hideResults() {
    const section = document.getElementById('results-section');
    if (section) section.classList.remove('show');
}

// ═══════════════════════════════════════════════════════════════════════════════
// NAVIGATION
// ═══════════════════════════════════════════════════════════════════════════════
function initNavigation() {
    const toggle = document.getElementById('nav-toggle');
    const links = document.getElementById('nav-links');
    if (toggle && links) {
        toggle.addEventListener('click', () => {
            links.classList.toggle('show');
        });
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// TABS (Vaccination page)
// ═══════════════════════════════════════════════════════════════════════════════
function switchTab(tabId) {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

    const btn = document.querySelector(`[data-tab="${tabId}"]`);
    const content = document.getElementById(tabId);
    if (btn) btn.classList.add('active');
    if (content) content.classList.add('active');
}
