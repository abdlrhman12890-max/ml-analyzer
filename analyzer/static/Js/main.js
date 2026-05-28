// === Bar animation on load ===
document.addEventListener('DOMContentLoaded', () => {
  setTimeout(() => {
    document.querySelectorAll('.feat-bar-fill').forEach(b => {
      b.style.width = b.dataset.w || '0%';
    });
  }, 400);
});

// === CSRF Token Helper ===
function getCookie(name) {
  let cookieValue = null;
  if (document.cookie && document.cookie !== '') {
    document.cookie.split(';').forEach(cookie => {
      const c = cookie.trim();
      if (c.startsWith(name + '=')) {
        cookieValue = decodeURIComponent(c.substring(name.length + 1));
      }
    });
  }
  return cookieValue;
}

// === File upload logic ===
let selectedFile = null;
let lastAnalysisData = null;

function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.add('drag-active');
}
function handleDragLeave(e) {
  document.getElementById('uploadZone').classList.remove('drag-active');
}
function handleDrop(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.remove('drag-active');
  const file = e.dataTransfer.files[0];
  if (file) processFile(file);
}
function handleFileSelect(e) {
  const file = e.target.files[0];
  if (file) processFile(file);
}

function processFile(file) {
  if (!file.name.toLowerCase().endsWith('.csv')) {
    showToast('❌ Only CSV files are accepted!');
    return;
  }
  selectedFile = file;
  document.getElementById('fileName').textContent = file.name;
  document.getElementById('fileSize').textContent = formatSize(file.size);
  document.getElementById('fileStatus').classList.add('show');
  document.getElementById('uploadBtn').disabled = false;
}

function removeFile() {
  selectedFile = null;
  document.getElementById('fileStatus').classList.remove('show');
  document.getElementById('fileInput').value = '';
  document.getElementById('progressWrap').classList.remove('show');
  document.getElementById('progressBar').style.width = '0%';
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

// === Upload + Backend ===
async function startUpload() {
  if (!selectedFile) {
    showToast('⚠️ Please select a CSV file first');
    return;
  }

  const btn = document.getElementById('uploadBtn');
  const progressWrap = document.getElementById('progressWrap');
  const bar = document.getElementById('progressBar');
  const pct = document.getElementById('progressPct');

  btn.disabled = true;
  btn.textContent = 'Analyzing...';
  progressWrap.classList.add('show');

  let progress = 0;
  const interval = setInterval(() => {
    progress += Math.random() * 15 + 5;
    if (progress >= 90) { progress = 90; clearInterval(interval); }
    bar.style.width = progress + '%';
    pct.textContent = Math.round(progress) + '%';
  }, 180);

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const response = await fetch('/api/analyze/', {
      method: 'POST',
      headers: {
        'X-CSRFToken': getCookie('csrftoken'),
      },
      body: formData,
    });

    const data = await response.json();

    clearInterval(interval);
    bar.style.width = '100%';
    pct.textContent = '100%';
    btn.textContent = '✓ Analysis Complete';
    btn.style.background = '#059669';
    showToast('✓ Analysis complete!');

    displayResults(data);

  } catch (error) {
    clearInterval(interval);
    console.error('Error:', error);
    showToast('❌ Cannot connect to backend!');
    btn.disabled = false;
    btn.textContent = 'Upload Dataset';
  }
}

// === Update UI with real data ===
function displayResults(data) {
  lastAnalysisData = data;

  // --- Data Overview ---
  const infoLists = document.querySelectorAll('.info-list');
  if (infoLists[0]) {
    infoLists[0].innerHTML = `
      <li>Rows: <strong>${data.rows}</strong></li>
      <li>Missing Values: <strong>${data.missing_percent}%</strong></li>
      <li>Target Column: <em>${data.target_column}</em></li>
    `;
  }

  // --- Best Model ---
  const modelName = document.querySelector('.model-name');
  const accuracyBadge = document.querySelector('.accuracy-badge');
  const problemBadge = document.querySelector('.model-card .info-card-title');

  if (modelName) modelName.textContent = data.best_model;

  if (problemBadge) {
    problemBadge.textContent = data.problem_type === 'classification'
      ? 'Best Model Selected 🔵 Classification'
      : 'Best Model Selected 🟠 Regression';
  }

  if (accuracyBadge) {
    if (data.problem_type === 'classification') {
      accuracyBadge.textContent = 'Accuracy : ' + data.accuracy + '%';
    } else {
      accuracyBadge.textContent = 'R² Score : ' + data.final_score + '%';
    }
  }

  // --- Preprocessing ---
  if (infoLists[1]) {
    infoLists[1].innerHTML = data.preprocessing
      .map(step => `<li>${step}</li>`).join('');
  }

  // --- Feature Importance ---
  const featBars = document.querySelector('.feat-bars');
  if (featBars && data.feature_importance) {
    const barColors = ['top-bar', 'bar-age', 'bar-fare', 'bar-pclass', 'bar-gender'];
    featBars.innerHTML = data.feature_importance.map((f, i) => `
      <div class="feat-bar-row">
        <div class="feat-label">${f.feature}</div>
        <div class="feat-bar-bg">
          <div class="feat-bar-fill ${barColors[i] || ''}"
               data-w="${Math.round(f.importance * 100)}%"
               style="width:${Math.round(f.importance * 100)}%">
          </div>
        </div>
      </div>
    `).join('');
  }

  // --- Confusion Matrix ---
  if (data.confusion_matrix) {
    const cm = data.confusion_matrix;
    const tp = document.querySelector('.cm-tp');
    const fp = document.querySelector('.cm-fp');
    const fn = document.querySelector('.cm-fn');
    const tn = document.querySelector('.cm-tn');
    if (tp) tp.textContent = cm[0][0];
    if (fp) fp.textContent = cm[0][1];
    if (fn) fn.textContent = cm[1][0];
    if (tn) tn.textContent = cm[1][1];
  }

  // --- ROC AUC ---
  if (data.roc_curve) {
    const aucText = document.querySelector('.roc-svg text[fill="white"]');
    if (aucText) aucText.textContent = 'AUC: ' + data.roc_curve.auc;
  }
}

// === Download Report ===
document.addEventListener('DOMContentLoaded', () => {
  const downloadBtn = document.querySelector('.btn-download');
  if (downloadBtn) {
    downloadBtn.addEventListener('click', async () => {
      if (!lastAnalysisData) {
        showToast('⚠️ Run analysis first!');
        return;
      }

      showToast('📄 Generating report...');

      try {
        const response = await fetch('/api/report/', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-CSRFToken': getCookie('csrftoken'),
          },
          body: JSON.stringify(lastAnalysisData),
        });

        if (!response.ok) throw new Error('Failed');

        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'ML_Analysis_Report.pdf';
        a.click();
        URL.revokeObjectURL(url);
        showToast('✅ Report downloaded!');

      } catch (error) {
        console.error('Error:', error);
        showToast('❌ Failed to generate report!');
      }
    });
  }
});

// === Toast ===
function showToast(msg) {
  const t = document.getElementById('toast');
  document.getElementById('toastMsg').textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 3000);
}