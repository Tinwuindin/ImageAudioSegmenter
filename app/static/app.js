(() => {
  const state = {
    selectedFile: null,
    jobId: null,
    durationSec: 0,
    speakers: [],
    profiles: [],
    pollTimer: null,
    activeClipBtn: null,
    selectedSegment: null, // { speakerId, segIndex }
    stopAudioAt: null,
    uncertainCursor: -1,
    overlapCursor: -1,
  };

  // DOM refs
  const gpuBadge = document.getElementById("gpuBadge");
  const releaseGpuBtn = document.getElementById("releaseGpuBtn");
  const profilesCountEl = document.getElementById("profilesCount");
  const openProfilesBtn = document.getElementById("openProfilesBtn");
  const closeProfilesBtn = document.getElementById("closeProfilesBtn");
  const closeProfilesBackdrop = document.getElementById("closeProfilesBackdrop");
  const profilesModal = document.getElementById("profilesModal");
  const profilesList = document.getElementById("profilesList");

  const recentJobsBar = document.getElementById("recentJobsBar");
  const recentJobsSelect = document.getElementById("recentJobsSelect");
  const loadRecentJobBtn = document.getElementById("loadRecentJobBtn");

  const dropzone = document.getElementById("dropzone");
  const audioFileInput = document.getElementById("audioFileInput");
  const dropzoneTitle = document.getElementById("dropzoneTitle");
  const dropzoneSub = document.getElementById("dropzoneSub");
  const localPathInput = document.getElementById("localPathInput");

  const numSpeakersSelect = document.getElementById("numSpeakersSelect");
  const distanceSlider = document.getElementById("distanceSlider");
  const distanceVal = document.getElementById("distanceVal");
  const switchPenaltySlider = document.getElementById("switchPenaltySlider");
  const switchPenaltyVal = document.getElementById("switchPenaltyVal");
  const overlapThresholdSlider = document.getElementById("overlapThresholdSlider");
  const overlapThresholdVal = document.getElementById("overlapThresholdVal");
  const profileThresholdSlider = document.getElementById("profileThresholdSlider");
  const profileThresholdVal = document.getElementById("profileThresholdVal");
  const mergeGapInput = document.getElementById("mergeGapInput");
  const minSegInput = document.getElementById("minSegInput");
  const detectOverlapsCheckbox = document.getElementById("detectOverlapsCheckbox");
  const matchProfilesCheckbox = document.getElementById("matchProfilesCheckbox");
  const guidedProfilesCheckbox = document.getElementById("guidedProfilesCheckbox");
  const analyzeBtn = document.getElementById("analyzeBtn");

  const progressWrap = document.getElementById("progressWrap");
  const progressBarFill = document.getElementById("progressBarFill");
  const progressText = document.getElementById("progressText");
  const progressPct = document.getElementById("progressPct");

  const stepSpeakers = document.getElementById("stepSpeakers");
  const stepExport = document.getElementById("stepExport");
  const mainAudioPlayer = document.getElementById("mainAudioPlayer");
  const timeReadout = document.getElementById("timeReadout");
  const liveActiveBadge = document.getElementById("liveActiveBadge");
  const liveIconsRow = document.getElementById("liveIconsRow");
  const sourceSummary = document.getElementById("sourceSummary");
  const timelineTracks = document.getElementById("timelineTracks");
  const speakersGrid = document.getElementById("speakersGrid");

  // Confidence & Recalibration controls
  const minConfSlider = document.getElementById("minConfSlider");
  const minConfVal = document.getElementById("minConfVal");
  const exportMinConfLabel = document.getElementById("exportMinConfLabel");
  const uncertainCountEl = document.getElementById("uncertainCount");
  const nextUncertainBtn = document.getElementById("nextUncertainBtn");
  const overlapCountEl = document.getElementById("overlapCount");
  const nextOverlapBtn = document.getElementById("nextOverlapBtn");
  const reclusterBtn = document.getElementById("reclusterBtn");
  const recalibrateBtn = document.getElementById("recalibrateBtn");

  // Segment editor controls
  const segmentEditor = document.getElementById("segmentEditor");
  const segEditorTitle = document.getElementById("segEditorTitle");
  const segEditorTime = document.getElementById("segEditorTime");
  const segEditorConf = document.getElementById("segEditorConf");
  const segPlayBtn = document.getElementById("segPlayBtn");
  const segReassignBtns = document.getElementById("segReassignBtns");
  const segAddSimultaneousBtns = document.getElementById("segAddSimultaneousBtns");
  const segSplitBtn = document.getElementById("segSplitBtn");
  const segDeleteBtn = document.getElementById("segDeleteBtn");
  const segCloseBtn = document.getElementById("segCloseBtn");

  // Export controls
  const seqNameInput = document.getElementById("seqNameInput");
  const resPresetSelect = document.getElementById("resPresetSelect");
  const customWidthField = document.getElementById("customWidthField");
  const customHeightField = document.getElementById("customHeightField");
  const widthInput = document.getElementById("widthInput");
  const heightInput = document.getElementById("heightInput");
  const fpsSelect = document.getElementById("fpsSelect");
  const leaveV1Checkbox = document.getElementById("leaveV1Checkbox");
  const filterLowConfCheckbox = document.getElementById("filterLowConfCheckbox");
  const includeAudioCheckbox = document.getElementById("includeAudioCheckbox");
  const exportXmlBtn = document.getElementById("exportXmlBtn");
  const exportInfo = document.getElementById("exportInfo");

  const clipPlayer = document.getElementById("clipPlayer");
  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(message, isError = false) {
    toastEl.textContent = message;
    toastEl.classList.toggle("error", isError);
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 4500);
  }

  function formatTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
  }

  function formatShortTime(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const mins = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function previewUrlFromPath(path) {
    if (!path || !path.trim()) return null;
    return `/api/icons/preview?path=${encodeURIComponent(path.trim())}`;
  }

  function getMinConfidenceThreshold() {
    return (Number(minConfSlider.value) || 0) / 100.0;
  }

  function isSegmentLowConfidence(seg) {
    if (seg.manual) return false;
    if (seg.confidence === undefined || seg.confidence === null) return false;
    return Number(seg.confidence) < getMinConfidenceThreshold();
  }

  function renderGpuBadge(info) {
    if (!info) return;
    if (info.cuda_available) {
      const usedMb = Math.round(info.vram_reserved_mb || info.vram_allocated_mb || 0);
      gpuBadge.textContent = info.model_loaded
        ? `GPU: ${info.gpu_name} (${usedMb} MB VRAM)`
        : `GPU: ${info.gpu_name} (libre)`;
      gpuBadge.className = "badge badge-gpu";
      releaseGpuBtn.classList.remove("hidden");
    } else {
      gpuBadge.textContent = "Modo CPU (sin CUDA)";
      gpuBadge.className = "badge badge-muted";
      releaseGpuBtn.classList.add("hidden");
    }
  }

  async function loadSystemInfo() {
    try {
      const res = await fetch("/api/system");
      const data = await res.json();
      renderGpuBadge(data.device_info);
      profilesCountEl.textContent = String(data.profiles_count ?? 0);
    } catch (err) {
      gpuBadge.textContent = "Error conectando al servidor";
    }
  }

  releaseGpuBtn.addEventListener("click", async () => {
    releaseGpuBtn.disabled = true;
    try {
      const res = await fetch("/api/gpu/release", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "No se pudo liberar la memoria de la GPU.");
      renderGpuBadge(data.device_info);
      const freed = Math.round(data.freed_reserved_mb || data.freed_allocated_mb || 0);
      if (data.was_loaded || freed > 0) {
        showToast(`Memoria GPU liberada (${freed} MB de VRAM liberados).`);
      } else {
        showToast("La memoria de la GPU ya estaba libre.");
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      releaseGpuBtn.disabled = false;
    }
  });

  async function loadRecentJobs() {
    try {
      const res = await fetch("/api/jobs");
      const data = await res.json();
      const jobs = data.jobs || [];
      if (!jobs.length) {
        recentJobsBar.classList.add("hidden");
        return;
      }
      recentJobsSelect.innerHTML = "";
      jobs.forEach((j) => {
        const opt = document.createElement("option");
        opt.value = j.job_id;
        opt.textContent = `${j.source_name} (${formatShortTime(j.duration_sec)} · ${j.speakers_count} hablantes)`;
        recentJobsSelect.appendChild(opt);
      });
      recentJobsBar.classList.remove("hidden");
    } catch (err) {
      console.error(err);
    }
  }

  loadRecentJobBtn.addEventListener("click", async () => {
    const id = recentJobsSelect.value;
    if (!id) return;
    try {
      const res = await fetch(`/api/jobs/${id}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "No se pudo abrir el proyecto.");
      state.jobId = id;
      onAnalysisDone(data);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  async function loadProfiles() {
    try {
      const res = await fetch("/api/profiles");
      const data = await res.json();
      state.profiles = data.profiles || [];
      profilesCountEl.textContent = String(state.profiles.length);
      renderProfilesModal();
    } catch (err) {
      console.error(err);
    }
  }

  // Dropzone & file selection
  audioFileInput.addEventListener("change", () => {
    if (audioFileInput.files && audioFileInput.files[0]) {
      setSelectedFile(audioFileInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      setSelectedFile(file);
    }
  });

  function setSelectedFile(file) {
    state.selectedFile = file;
    dropzoneTitle.textContent = file.name;
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    dropzoneSub.textContent = `${sizeMb} MB listo para analizar`;
    localPathInput.value = "";
  }

  distanceSlider.addEventListener("input", () => {
    distanceVal.textContent = Number(distanceSlider.value).toFixed(2);
  });

  switchPenaltySlider.addEventListener("input", () => {
    switchPenaltyVal.textContent = Number(switchPenaltySlider.value).toFixed(2);
  });

  overlapThresholdSlider.addEventListener("input", () => {
    overlapThresholdVal.textContent = Number(overlapThresholdSlider.value).toFixed(2);
  });

  profileThresholdSlider.addEventListener("input", () => {
    profileThresholdVal.textContent = `${profileThresholdSlider.value}%`;
  });

  minConfSlider.addEventListener("input", () => {
    const val = `${minConfSlider.value}%`;
    minConfVal.textContent = val;
    exportMinConfLabel.textContent = val;
    renderTimeline();
  });

  resPresetSelect.addEventListener("change", () => {
    const val = resPresetSelect.value;
    if (val === "custom") {
      customWidthField.classList.remove("hidden");
      customHeightField.classList.remove("hidden");
    } else {
      customWidthField.classList.add("hidden");
      customHeightField.classList.add("hidden");
      const [w, h] = val.split("x").map(Number);
      widthInput.value = w;
      heightInput.value = h;
    }
  });

  leaveV1Checkbox.addEventListener("change", () => {
    renderTimeline();
    renderSpeakers();
  });

  // Start analysis
  analyzeBtn.addEventListener("click", async () => {
    const localPath = localPathInput.value.trim();
    if (!state.selectedFile && !localPath) {
      showToast("Selecciona un archivo de audio/video o indica su ruta local.", true);
      return;
    }

    const form = new FormData();
    if (localPath) {
      form.append("local_path", localPath);
    } else {
      form.append("file", state.selectedFile);
    }
    form.append("num_speakers", numSpeakersSelect.value);
    form.append("distance_threshold", distanceSlider.value);
    form.append("switch_penalty", switchPenaltySlider.value);
    form.append("detect_overlaps", detectOverlapsCheckbox.checked ? "true" : "false");
    form.append("overlap_threshold", overlapThresholdSlider.value);
    form.append("min_segment_sec", minSegInput.value);
    form.append("merge_gap_sec", mergeGapInput.value);
    form.append("match_profiles", matchProfilesCheckbox.checked ? "true" : "false");
    form.append("use_guided_profiles", guidedProfilesCheckbox.checked ? "true" : "false");
    form.append("profile_threshold", String(Number(profileThresholdSlider.value) / 100.0));

    analyzeBtn.disabled = true;
    progressWrap.classList.remove("hidden");
    setProgress(2, "Subiendo y preparando archivo...");
    exportInfo.classList.add("hidden");

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "No se pudo iniciar el análisis.");
      }
      state.jobId = data.job_id;
      pollJobStatus();
    } catch (err) {
      analyzeBtn.disabled = false;
      showToast(err.message, true);
    }
  });

  function setProgress(pct, text) {
    progressBarFill.style.width = `${pct}%`;
    progressPct.textContent = `${pct}%`;
    progressText.textContent = text;
  }

  function pollJobStatus() {
    clearTimeout(state.pollTimer);
    if (!state.jobId) return;

    fetch(`/api/jobs/${state.jobId}`)
      .then((res) => res.json())
      .then((data) => {
        setProgress(data.progress || 0, data.message || "Procesando...");
        if (data.status === "running") {
          state.pollTimer = setTimeout(pollJobStatus, 650);
          return;
        }
        analyzeBtn.disabled = false;
        if (data.status === "error") {
          showToast(data.message || "Error al analizar el audio.", true);
          return;
        }
        loadRecentJobs();
        loadSystemInfo();
        onAnalysisDone(data);
      })
      .catch((err) => {
        analyzeBtn.disabled = false;
        showToast(`Error consultando estado: ${err.message}`, true);
      });
  }

  function onAnalysisDone(data) {
    state.durationSec = Number(data.duration_sec) || 0;
    state.speakers = data.speakers || [];
    state.selectedSegment = null;
    state.uncertainCursor = -1;
    segmentEditor.classList.add("hidden");

    if (data.settings_used) {
      const s = data.settings_used;
      if (s.num_speakers) numSpeakersSelect.value = String(s.num_speakers);
      if (s.distance_threshold !== undefined) {
        distanceSlider.value = String(s.distance_threshold);
        distanceVal.textContent = Number(s.distance_threshold).toFixed(2);
      }
      if (s.switch_penalty !== undefined) {
        switchPenaltySlider.value = String(s.switch_penalty);
        switchPenaltyVal.textContent = Number(s.switch_penalty).toFixed(2);
      }
      if (s.detect_overlaps !== undefined) {
        detectOverlapsCheckbox.checked = !!s.detect_overlaps;
      }
      if (s.overlap_threshold !== undefined) {
        overlapThresholdSlider.value = String(s.overlap_threshold);
        overlapThresholdVal.textContent = Number(s.overlap_threshold).toFixed(2);
      }
      if (s.merge_gap_sec !== undefined) mergeGapInput.value = String(s.merge_gap_sec);
      if (s.min_segment_sec !== undefined) minSegInput.value = String(s.min_segment_sec);
    }

    const stem = (data.source_name || "Secuencia").replace(/\.[^.]+$/, "");
    seqNameInput.value = `${stem}_Iconos`;

    mainAudioPlayer.src = data.playback_url;
    sourceSummary.textContent = `${data.source_name} · ${formatTime(state.durationSec)} · ${state.speakers.length} hablante(s)`;
    timeReadout.textContent = `00:00.0 / ${formatTime(state.durationSec)}`;

    stepSpeakers.classList.remove("hidden");
    stepExport.classList.remove("hidden");

    renderAllSpeakerViews();
    showToast(`Listo: ${state.speakers.length} hablante(s) cargado(s).`);
    stepSpeakers.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function getTrackNumberForSpeaker(speakerId) {
    const startTrack = leaveV1Checkbox.checked ? 2 : 1;
    let idx = 0;
    for (const spk of state.speakers) {
      if (spk.enabled) {
        if (spk.speaker_id === speakerId) return `V${startTrack + idx}`;
        idx += 1;
      }
    }
    return "Off";
  }

  function recomputeSpeakerTotals() {
    for (const spk of state.speakers) {
      spk.segments = (spk.segments || []).sort((a, b) => a.start - b.start);
      spk.total_speech_sec = Number(
        spk.segments.reduce((acc, s) => acc + Math.max(0, s.end - s.start), 0).toFixed(2)
      );
    }
  }

  function renderAllSpeakerViews() {
    recomputeSpeakerTotals();
    renderLiveStage();
    renderTimeline();
    renderSegmentEditor();
    renderSpeakers();
  }

  function renderLiveStage() {
    liveIconsRow.innerHTML = "";
    state.speakers.forEach((spk) => {
      if (!spk.enabled) return;
      const div = document.createElement("div");
      div.className = "live-avatar";
      div.dataset.speakerId = spk.speaker_id;

      const box = document.createElement("div");
      box.className = "live-avatar-box";
      box.style.borderColor = spk.color;

      const url = spk.icon_preview_url || previewUrlFromPath(spk.icon_path);
      if (url) {
        const img = document.createElement("img");
        img.src = url;
        img.alt = spk.name;
        img.onerror = () => {
          box.textContent = spk.name.slice(0, 2).toUpperCase();
        };
        box.appendChild(img);
      } else {
        box.textContent = spk.name.slice(0, 2).toUpperCase();
      }

      const nameEl = document.createElement("div");
      nameEl.className = "live-avatar-name";
      nameEl.textContent = spk.name;

      div.appendChild(box);
      div.appendChild(nameEl);
      liveIconsRow.appendChild(div);
    });
    updatePlayheadAndLiveStage();
  }

  function collectUncertainSegments() {
    const list = [];
    state.speakers.forEach((spk) => {
      if (!spk.enabled) return;
      (spk.segments || []).forEach((seg, segIndex) => {
        if (isSegmentLowConfidence(seg)) {
          list.push({ speakerId: spk.speaker_id, segIndex, start: seg.start, seg });
        }
      });
    });
    list.sort((a, b) => a.start - b.start);
    return list;
  }

  function collectOverlapMoments() {
    // Find intervals where 2 or more enabled speakers are active simultaneously
    const events = [];
    state.speakers.forEach((spk) => {
      if (!spk.enabled) return;
      (spk.segments || []).forEach((seg, segIndex) => {
        events.push({ t: seg.start, delta: 1, speakerId: spk.speaker_id, segIndex });
        events.push({ t: seg.end, delta: -1, speakerId: spk.speaker_id, segIndex });
      });
    });
    events.sort((a, b) => a.t - b.t || a.delta - b.delta);

    const active = new Map();
    const moments = [];
    let inOverlap = false;
    let ovStart = 0;
    let sampleRef = null;

    for (const ev of events) {
      if (ev.delta > 0) {
        active.set(ev.speakerId, ev.segIndex);
      } else {
        active.delete(ev.speakerId);
      }
      if (!inOverlap && active.size >= 2) {
        inOverlap = true;
        ovStart = ev.t;
        const firstEntry = active.entries().next().value;
        sampleRef = { speakerId: firstEntry[0], segIndex: firstEntry[1] };
      } else if (inOverlap && active.size < 2) {
        inOverlap = false;
        if (ev.t - ovStart >= 0.12 && sampleRef) {
          moments.push({ start: ovStart, end: ev.t, speakerId: sampleRef.speakerId, segIndex: sampleRef.segIndex });
        }
      }
    }
    return moments;
  }

  function segmentOverlapsAnotherSpeaker(ownerId, seg) {
    for (const other of state.speakers) {
      if (!other.enabled || other.speaker_id === ownerId) continue;
      for (const oseg of other.segments || []) {
        const overlapLen = Math.min(seg.end, oseg.end) - Math.max(seg.start, oseg.start);
        if (overlapLen >= 0.12) return true;
      }
    }
    return false;
  }

  function renderTimeline() {
    timelineTracks.innerHTML = "";
    const dur = Math.max(state.durationSec, 0.1);
    const uncertain = collectUncertainSegments();
    uncertainCountEl.textContent = String(uncertain.length);
    nextUncertainBtn.disabled = uncertain.length === 0;

    const overlaps = collectOverlapMoments();
    overlapCountEl.textContent = String(overlaps.length);
    nextOverlapBtn.disabled = overlaps.length === 0;

    state.speakers.forEach((spk) => {
      const row = document.createElement("div");
      row.className = "tl-row";
      if (!spk.enabled) row.style.opacity = "0.4";

      const label = document.createElement("div");
      label.className = "tl-label";
      label.innerHTML = `
        <span class="tl-track-tag">${getTrackNumberForSpeaker(spk.speaker_id)}</span>
        <span class="color-dot" style="background:${spk.color}"></span>
        <span class="tl-label-name" title="${escapeHtml(spk.name)}">${escapeHtml(spk.name)}</span>
      `;

      const lane = document.createElement("div");
      lane.className = "tl-lane";
      lane.addEventListener("click", (e) => {
        if (e.target.classList.contains("tl-seg")) return;
        const rect = lane.getBoundingClientRect();
        const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
        state.stopAudioAt = null;
        mainAudioPlayer.currentTime = ratio * dur;
        mainAudioPlayer.play().catch(() => {});
        updatePlayheadAndLiveStage();
      });

      (spk.segments || []).forEach((seg, segIndex) => {
        const segEl = document.createElement("div");
        segEl.className = "tl-seg";
        const isOv = !!seg.overlap || segmentOverlapsAnotherSpeaker(spk.speaker_id, seg);
        if (isSegmentLowConfidence(seg)) segEl.classList.add("low-conf");
        if (seg.manual) segEl.classList.add("manual-seg");
        if (isOv) segEl.classList.add("overlap-seg");
        if (
          state.selectedSegment &&
          state.selectedSegment.speakerId === spk.speaker_id &&
          state.selectedSegment.segIndex === segIndex
        ) {
          segEl.classList.add("selected-seg");
        }

        const leftPct = (seg.start / dur) * 100;
        const widthPct = ((seg.end - seg.start) / dur) * 100;
        segEl.style.left = `${leftPct}%`;
        segEl.style.width = `${Math.max(0.25, widthPct)}%`;
        segEl.style.backgroundColor = spk.color;

        const confLabel = seg.manual
          ? "Corregido manualmente"
          : seg.confidence != null
          ? `Confianza: ${Math.round(seg.confidence * 100)}%`
          : "";
        const ovLabel = isOv ? " · Simultáneo (varias voces)" : "";
        segEl.title = `${spk.name}: ${formatTime(seg.start)} - ${formatTime(seg.end)}${confLabel ? " · " + confLabel : ""}${ovLabel}`;

        segEl.addEventListener("click", (e) => {
          e.stopPropagation();
          selectSegment(spk.speaker_id, segIndex, true);
        });

        lane.appendChild(segEl);
      });

      const playhead = document.createElement("div");
      playhead.className = "tl-playhead";
      playhead.style.left = "0%";
      lane.appendChild(playhead);

      row.appendChild(label);
      row.appendChild(lane);
      timelineTracks.appendChild(row);
    });
    updatePlayheadAndLiveStage();
  }

  function selectSegment(speakerId, segIndex, autoPlay = false) {
    const spk = state.speakers.find((s) => s.speaker_id === speakerId);
    if (!spk || !spk.segments?.[segIndex]) {
      state.selectedSegment = null;
      segmentEditor.classList.add("hidden");
      return;
    }
    state.selectedSegment = { speakerId, segIndex };
    renderTimeline();
    renderSegmentEditor();
    if (autoPlay) {
      playSelectedSegment();
    }
  }

  function getSelectedSegmentObj() {
    if (!state.selectedSegment) return null;
    const spk = state.speakers.find((s) => s.speaker_id === state.selectedSegment.speakerId);
    if (!spk) return null;
    const seg = spk.segments?.[state.selectedSegment.segIndex];
    if (!seg) return null;
    return { spk, seg, segIndex: state.selectedSegment.segIndex };
  }

  function playSelectedSegment() {
    const found = getSelectedSegmentObj();
    if (!found) return;
    clipPlayer.pause();
    state.stopAudioAt = found.seg.end;
    mainAudioPlayer.currentTime = Math.max(0, found.seg.start);
    mainAudioPlayer.play().catch(() => {});
  }

  function renderSegmentEditor() {
    const found = getSelectedSegmentObj();
    if (!found) {
      segmentEditor.classList.add("hidden");
      return;
    }
    const { spk, seg, segIndex } = found;
    segmentEditor.classList.remove("hidden");
    segEditorTitle.textContent = `Clip de ${spk.name}`;
    segEditorTime.textContent = `${formatTime(seg.start)} → ${formatTime(seg.end)} (${(seg.end - seg.start).toFixed(2)}s)`;

    if (seg.manual) {
      segEditorConf.textContent = "Corregido manualmente (fijo)";
      segEditorConf.className = "badge badge-gpu";
    } else if (seg.confidence != null) {
      const pct = Math.round(seg.confidence * 100);
      segEditorConf.textContent = `Confianza: ${pct}%`;
      segEditorConf.className = isSegmentLowConfidence(seg) ? "badge badge-warn" : "badge badge-match";
    } else {
      segEditorConf.textContent = "Sin puntuación (re-aplica ajustes para calcular)";
      segEditorConf.className = "badge badge-muted";
    }

    segReassignBtns.innerHTML = "";
    segAddSimultaneousBtns.innerHTML = "";
    state.speakers.forEach((other) => {
      if (other.speaker_id === spk.speaker_id) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-sm btn-secondary";
      btn.style.borderColor = other.color;
      btn.textContent = other.name;
      btn.addEventListener("click", () => {
        const [moved] = spk.segments.splice(segIndex, 1);
        moved.manual = true;
        moved.confidence = 1.0;
        other.segments.push(moved);
        other.segments.sort((a, b) => a.start - b.start);
        const newIdx = other.segments.indexOf(moved);
        state.selectedSegment = { speakerId: other.speaker_id, segIndex: newIdx };
        persistSpeakersDebounced(true);
        renderAllSpeakerViews();
        showToast(`Clip reasignado a ${other.name}.`);
      });
      segReassignBtns.appendChild(btn);

      // Simultaneous multi-speaker button (+ Also speaking here)
      const alreadyPresent = (other.segments || []).some(
        (oseg) => Math.min(seg.end, oseg.end) - Math.max(seg.start, oseg.start) >= 0.15
      );
      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.className = alreadyPresent ? "btn btn-sm btn-overlap" : "btn btn-sm btn-secondary";
      addBtn.style.borderColor = other.color;
      addBtn.textContent = alreadyPresent ? `✓ ${other.name}` : `+ ${other.name}`;
      addBtn.disabled = alreadyPresent;
      addBtn.title = alreadyPresent
        ? `${other.name} ya está marcado hablando en este instante`
        : `Marcar que ${other.name} también habla al mismo tiempo que ${spk.name}`;
      addBtn.addEventListener("click", () => {
        seg.overlap = true;
        other.segments.push({
          start: seg.start,
          end: seg.end,
          confidence: 1.0,
          manual: true,
          overlap: true,
        });
        other.segments.sort((a, b) => a.start - b.start);
        persistSpeakersDebounced(true);
        renderAllSpeakerViews();
        showToast(`Añadido ${other.name} hablando simultáneamente en ${formatTime(seg.start)}–${formatTime(seg.end)}.`);
      });
      segAddSimultaneousBtns.appendChild(addBtn);
    });
  }

  segPlayBtn.addEventListener("click", playSelectedSegment);

  segSplitBtn.addEventListener("click", () => {
    const found = getSelectedSegmentObj();
    if (!found) return;
    const { spk, seg, segIndex } = found;
    const t = mainAudioPlayer.currentTime || 0;
    if (t <= seg.start + 0.1 || t >= seg.end - 0.1) {
      showToast("Coloca el cabezal de reproducción dentro de este segmento antes de dividir.", true);
      return;
    }
    const splitPoint = Number(t.toFixed(3));
    const rightSeg = {
      start: splitPoint,
      end: seg.end,
      confidence: seg.confidence,
      manual: true,
    };
    seg.end = splitPoint;
    seg.manual = true;
    spk.segments.splice(segIndex + 1, 0, rightSeg);
    state.selectedSegment = { speakerId: spk.speaker_id, segIndex: segIndex + 1 };
    persistSpeakersDebounced(true);
    renderAllSpeakerViews();
    showToast(`Segmento dividido en ${formatTime(splitPoint)}. Ahora puedes mover la segunda mitad a otro hablante.`);
  });

  segDeleteBtn.addEventListener("click", () => {
    const found = getSelectedSegmentObj();
    if (!found) return;
    found.spk.segments.splice(found.segIndex, 1);
    state.selectedSegment = null;
    persistSpeakersDebounced(true);
    renderAllSpeakerViews();
    showToast("Segmento eliminado.");
  });

  segCloseBtn.addEventListener("click", () => {
    state.selectedSegment = null;
    segmentEditor.classList.add("hidden");
    renderTimeline();
  });

  nextUncertainBtn.addEventListener("click", () => {
    const list = collectUncertainSegments();
    if (!list.length) {
      showToast("No hay segmentos por debajo del umbral de confianza.");
      return;
    }
    state.uncertainCursor = (state.uncertainCursor + 1) % list.length;
    const target = list[state.uncertainCursor];
    selectSegment(target.speakerId, target.segIndex, true);
  });

  nextOverlapBtn.addEventListener("click", () => {
    const list = collectOverlapMoments();
    if (!list.length) {
      showToast("No hay momentos simultáneos detectados (puedes bajar 'Sensibilidad de voces simultáneas' y re-aplicar).");
      return;
    }
    state.overlapCursor = (state.overlapCursor + 1) % list.length;
    const target = list[state.overlapCursor];
    selectSegment(target.speakerId, target.segIndex, false);
    state.stopAudioAt = target.end;
    mainAudioPlayer.currentTime = Math.max(0, target.start);
    mainAudioPlayer.play().catch(() => {});
  });

  // Instant recluster / recalibrate
  async function runRecalibrate(mode) {
    if (!state.jobId) return;
    reclusterBtn.disabled = true;
    recalibrateBtn.disabled = true;

    try {
      const payload = {
        mode,
        num_speakers: numSpeakersSelect.value ? Number(numSpeakersSelect.value) : null,
        distance_threshold: Number(distanceSlider.value),
        min_segment_sec: Number(minSegInput.value),
        merge_gap_sec: Number(mergeGapInput.value),
        switch_penalty: Number(switchPenaltySlider.value),
        detect_overlaps: detectOverlapsCheckbox.checked,
        overlap_threshold: Number(overlapThresholdSlider.value),
        use_guided_profiles: guidedProfilesCheckbox.checked,
        match_profiles: matchProfilesCheckbox.checked,
        profile_threshold: Number(profileThresholdSlider.value) / 100.0,
        speakers: state.speakers.map((s) => ({
          speaker_id: s.speaker_id,
          name: s.name,
          enabled: !!s.enabled,
          icon_path: s.icon_path || "",
          segments: (s.segments || []).map((seg) => ({
            start: seg.start,
            end: seg.end,
            confidence: seg.confidence ?? null,
            manual: !!seg.manual,
          })),
        })),
      };

      const res = await fetch(`/api/jobs/${state.jobId}/recalibrate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "No se pudo recalibrar.");

      state.speakers = data.speakers || [];
      state.selectedSegment = null;
      state.uncertainCursor = -1;
      renderAllSpeakerViews();
      showToast(
        mode === "from_corrections"
          ? "Voces recalibradas con tus correcciones (tus clips corregidos se mantuvieron fijos)."
          : "Ajustes re-aplicados instantáneamente."
      );
    } catch (err) {
      showToast(err.message, true);
    } finally {
      reclusterBtn.disabled = false;
      recalibrateBtn.disabled = false;
    }
  }

  reclusterBtn.addEventListener("click", () => runRecalibrate("recluster"));
  recalibrateBtn.addEventListener("click", () => runRecalibrate("from_corrections"));

  function updatePlayheadAndLiveStage() {
    const t = mainAudioPlayer.currentTime || 0;
    if (state.stopAudioAt !== null && t >= state.stopAudioAt) {
      mainAudioPlayer.pause();
      state.stopAudioAt = null;
    }

    const dur = Math.max(state.durationSec, 0.1);
    const pct = Math.min(100, Math.max(0, (t / dur) * 100));

    timeReadout.textContent = `${formatTime(t)} / ${formatTime(state.durationSec)}`;
    timelineTracks.querySelectorAll(".tl-playhead").forEach((el) => {
      el.style.left = `${pct}%`;
    });

    const speakingIds = new Set();
    for (const spk of state.speakers) {
      if (!spk.enabled) continue;
      for (const seg of spk.segments || []) {
        if (t >= seg.start && t <= seg.end) {
          speakingIds.add(spk.speaker_id);
          break;
        }
      }
    }

    liveIconsRow.querySelectorAll(".live-avatar").forEach((el) => {
      el.classList.toggle("speaking", speakingIds.has(el.dataset.speakerId));
    });

    if (liveActiveBadge) {
      if (speakingIds.size === 0) {
        liveActiveBadge.textContent = "Silencio";
        liveActiveBadge.className = "badge badge-muted";
      } else if (speakingIds.size === 1) {
        liveActiveBadge.textContent = "1 persona hablando";
        liveActiveBadge.className = "badge badge-match";
      } else {
        liveActiveBadge.textContent = `${speakingIds.size} personas hablando a la vez`;
        liveActiveBadge.className = "badge badge-overlap";
      }
    }
  }

  mainAudioPlayer.addEventListener("timeupdate", updatePlayheadAndLiveStage);
  mainAudioPlayer.addEventListener("seeked", updatePlayheadAndLiveStage);

  function playSampleClip(url, btn) {
    if (state.activeClipBtn === btn && !clipPlayer.paused) {
      clipPlayer.pause();
      btn.classList.remove("playing");
      state.activeClipBtn = null;
      return;
    }
    if (state.activeClipBtn) {
      state.activeClipBtn.classList.remove("playing");
    }
    mainAudioPlayer.pause();
    clipPlayer.src = url;
    clipPlayer.play().catch(() => {});
    btn.classList.add("playing");
    state.activeClipBtn = btn;
  }

  clipPlayer.addEventListener("ended", () => {
    if (state.activeClipBtn) {
      state.activeClipBtn.classList.remove("playing");
      state.activeClipBtn = null;
    }
  });

  function renderSpeakers() {
    speakersGrid.innerHTML = "";
    if (!state.speakers.length) {
      speakersGrid.innerHTML = `<p class="muted">No se detectó voz en este archivo.</p>`;
      return;
    }

    state.speakers.forEach((spk) => {
      const card = document.createElement("div");
      card.className = `speaker-card ${spk.enabled ? "" : "disabled-card"}`;

      const matchBadge = spk.matched_profile_name
        ? `<span class="badge badge-match">Perfil: ${escapeHtml(spk.matched_profile_name)} (${Math.round((spk.match_similarity || 1) * 100)}%)</span>`
        : "";

      const top = document.createElement("div");
      top.className = "speaker-top";
      top.innerHTML = `
        <div class="speaker-track-info">
          <span class="tl-track-tag">${getTrackNumberForSpeaker(spk.speaker_id)}</span>
          <span class="color-dot" style="background:${spk.color}"></span>
          <span class="muted">${spk.segments.length} clips · ${spk.total_speech_sec}s</span>
          ${matchBadge}
        </div>
      `;

      const enableLabel = document.createElement("label");
      enableLabel.className = "checkbox-inline";
      const enableCb = document.createElement("input");
      enableCb.type = "checkbox";
      enableCb.checked = !!spk.enabled;
      enableCb.addEventListener("change", () => {
        spk.enabled = enableCb.checked;
        persistSpeakersDebounced();
        renderAllSpeakerViews();
      });
      enableLabel.appendChild(enableCb);
      enableLabel.appendChild(document.createTextNode("Incluir"));
      top.appendChild(enableLabel);
      card.appendChild(top);

      // Name input
      const nameField = document.createElement("div");
      nameField.className = "field";
      const nameLbl = document.createElement("label");
      nameLbl.textContent = "Nombre de la persona";
      const nameInp = document.createElement("input");
      nameInp.type = "text";
      nameInp.value = spk.name;
      nameInp.addEventListener("input", () => {
        spk.name = nameInp.value;
        renderLiveStage();
        renderTimeline();
        renderSegmentEditor();
        persistSpeakersDebounced();
      });
      nameField.appendChild(nameLbl);
      nameField.appendChild(nameInp);
      card.appendChild(nameField);

      // Voice samples
      const clipsRow = document.createElement("div");
      clipsRow.className = "clips-row";
      (spk.sample_clips || []).forEach((clip, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "clip-btn";
        btn.textContent = `▶ Muestra ${idx + 1} (${formatShortTime(clip.start)})`;
        btn.addEventListener("click", () => playSampleClip(clip.url, btn));
        clipsRow.appendChild(btn);
      });
      card.appendChild(clipsRow);

      // PNG assignment
      const iconRow = document.createElement("div");
      iconRow.className = "icon-assign-row";

      const thumb = document.createElement("div");
      thumb.className = "icon-thumb";
      const updateThumb = () => {
        thumb.innerHTML = "";
        const url = spk.icon_preview_url || previewUrlFromPath(spk.icon_path);
        if (url) {
          const img = document.createElement("img");
          img.src = url;
          img.alt = spk.name;
          img.onerror = () => {
            thumb.textContent = "Sin vista previa";
          };
          thumb.appendChild(img);
        } else {
          thumb.textContent = "Sin PNG";
        }
      };
      updateThumb();

      const iconControls = document.createElement("div");
      iconControls.className = "icon-controls";

      const uploadLabel = document.createElement("label");
      uploadLabel.className = "btn btn-secondary btn-sm";
      uploadLabel.style.textAlign = "center";
      uploadLabel.textContent = "Subir icono .png";
      const fileInp = document.createElement("input");
      fileInp.type = "file";
      fileInp.accept = ".png,.jpg,.jpeg,.webp,image/png";
      fileInp.hidden = true;
      fileInp.addEventListener("change", async () => {
        if (!fileInp.files?.[0]) return;
        const fd = new FormData();
        fd.append("file", fileInp.files[0]);
        try {
          const res = await fetch("/api/icons/upload", { method: "POST", body: fd });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "Error al subir la imagen.");
          spk.icon_path = data.icon_path;
          spk.icon_preview_url = data.preview_url;
          pathInp.value = data.icon_path;
          updateThumb();
          renderLiveStage();
          persistSpeakersDebounced();
          showToast(`Ícono asignado a ${spk.name}`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
      uploadLabel.appendChild(fileInp);

      const pathInp = document.createElement("input");
      pathInp.type = "text";
      pathInp.placeholder = "o pega ruta local: D:\\Iconos\\persona.png";
      pathInp.value = spk.icon_path || "";
      pathInp.addEventListener("change", () => {
        spk.icon_path = pathInp.value.trim();
        spk.icon_preview_url = previewUrlFromPath(spk.icon_path);
        updateThumb();
        renderLiveStage();
        persistSpeakersDebounced();
      });

      iconControls.appendChild(uploadLabel);
      iconControls.appendChild(pathInp);
      iconRow.appendChild(thumb);
      iconRow.appendChild(iconControls);
      card.appendChild(iconRow);

      // Profile & merge actions
      const actions = document.createElement("div");
      actions.className = "speaker-actions";

      const saveProfBtn = document.createElement("button");
      saveProfBtn.type = "button";
      saveProfBtn.className = "btn btn-secondary btn-sm";
      saveProfBtn.textContent = spk.matched_profile_id ? "Actualizar perfil de voz" : "Guardar como perfil de voz";
      saveProfBtn.addEventListener("click", async () => {
        try {
          const res = await fetch("/api/profiles/from-speaker", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              job_id: state.jobId,
              speaker_id: spk.speaker_id,
              name: spk.name,
              icon_path: spk.icon_path,
              profile_id: spk.matched_profile_id || null,
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "Error guardando perfil.");
          spk.matched_profile_id = data.profile.id;
          spk.matched_profile_name = data.profile.name;
          spk.match_similarity = 1.0;
          await loadProfiles();
          renderSpeakers();
          showToast(`Perfil de voz "${data.profile.name}" guardado.`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
      actions.appendChild(saveProfBtn);

      if (state.speakers.length > 1) {
        const mergeRow = document.createElement("div");
        mergeRow.className = "merge-row";
        const mergeSelect = document.createElement("select");
        const placeholderOpt = document.createElement("option");
        placeholderOpt.value = "";
        placeholderOpt.textContent = "Fusionar esta voz con...";
        mergeSelect.appendChild(placeholderOpt);
        state.speakers.forEach((other) => {
          if (other.speaker_id === spk.speaker_id) return;
          const opt = document.createElement("option");
          opt.value = other.speaker_id;
          opt.textContent = other.name;
          mergeSelect.appendChild(opt);
        });

        const mergeBtn = document.createElement("button");
        mergeBtn.type = "button";
        mergeBtn.className = "btn btn-secondary btn-sm";
        mergeBtn.textContent = "Fusionar";
        mergeBtn.addEventListener("click", async () => {
          const targetId = mergeSelect.value;
          if (!targetId) {
            showToast("Elige el hablante destino para fusionar.", true);
            return;
          }
          try {
            const res = await fetch(`/api/jobs/${state.jobId}/merge-speakers`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                source_speaker_id: spk.speaker_id,
                target_speaker_id: targetId,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "No se pudo fusionar.");
            state.speakers = data.speakers;
            state.selectedSegment = null;
            renderAllSpeakerViews();
            showToast("Hablantes fusionados correctamente.");
          } catch (err) {
            showToast(err.message, true);
          }
        });

        mergeRow.appendChild(mergeSelect);
        mergeRow.appendChild(mergeBtn);
        actions.appendChild(mergeRow);
      }

      card.appendChild(actions);
      speakersGrid.appendChild(card);
    });
  }

  let saveTimer = null;
  function persistSpeakersDebounced(includeSegments = false) {
    if (!state.jobId) return;
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      fetch(`/api/jobs/${state.jobId}/update-speakers`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          speakers: state.speakers.map((s) => {
            const item = {
              speaker_id: s.speaker_id,
              name: s.name,
              enabled: !!s.enabled,
              icon_path: s.icon_path || "",
            };
            if (includeSegments) {
              item.segments = (s.segments || []).map((seg) => ({
                start: seg.start,
                end: seg.end,
                confidence: seg.confidence ?? null,
                manual: !!seg.manual,
                overlap: !!seg.overlap,
              }));
            }
            return item;
          }),
        }),
      }).catch(() => {});
    }, 250);
  }

  // Export Premiere XML
  exportXmlBtn.addEventListener("click", async () => {
    if (!state.jobId) return;
    exportXmlBtn.disabled = true;
    exportInfo.classList.add("hidden");

    try {
      const payload = {
        job_id: state.jobId,
        sequence_name: seqNameInput.value.trim() || "AutoImageAudio_Speakers",
        width: Number(widthInput.value) || 1920,
        height: Number(heightInput.value) || 1080,
        fps: fpsSelect.value,
        leave_v1_empty: leaveV1Checkbox.checked,
        include_audio: includeAudioCheckbox.checked,
        min_confidence: filterLowConfCheckbox.checked ? getMinConfidenceThreshold() : 0.0,
        speakers: state.speakers.map((s) => ({
          speaker_id: s.speaker_id,
          name: s.name,
          icon_path: s.icon_path || "",
          enabled: !!s.enabled,
          segments: s.segments || [],
        })),
      };

      const res = await fetch("/api/export-xml", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "No se pudo generar el XML.");
      }

      const savedPath = res.headers.get("X-Saved-Path") || "";
      const blob = await res.blob();
      const disp = res.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="([^"]+)"/);
      const filename = match ? match[1] : `${payload.sequence_name}.xml`;

      const dlUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = dlUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(dlUrl);

      exportInfo.innerHTML = `
        <strong>XML generado: ${escapeHtml(filename)}</strong><br/>
        En Adobe Premiere Pro ve a <strong>Archivo &rarr; Importar (Ctrl+I)</strong> y abre este archivo.<br/>
        ${savedPath ? `<small>Copia guardada en: <code>${escapeHtml(savedPath)}</code></small>` : ""}
      `;
      exportInfo.classList.remove("hidden");
      showToast("XML descargado. Listo para importar en Premiere Pro.");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      exportXmlBtn.disabled = false;
    }
  });

  // Profiles Modal
  function openProfilesModal() {
    profilesModal.classList.remove("hidden");
    loadProfiles();
  }
  function closeProfilesModal() {
    profilesModal.classList.add("hidden");
  }
  openProfilesBtn.addEventListener("click", openProfilesModal);
  closeProfilesBtn.addEventListener("click", closeProfilesModal);
  closeProfilesBackdrop.addEventListener("click", closeProfilesModal);

  function renderProfilesModal() {
    profilesList.innerHTML = "";
    if (!state.profiles.length) {
      profilesList.innerHTML = `<p class="muted">Todavía no has guardado ningún perfil de voz. Analiza un audio y haz clic en "Guardar como perfil de voz" en cualquier hablante.</p>`;
      return;
    }

    state.profiles.forEach((prof) => {
      const row = document.createElement("div");
      row.className = "profile-item";

      const thumb = document.createElement("div");
      thumb.className = "icon-thumb";
      thumb.style.width = "60px";
      thumb.style.height = "60px";
      if (prof.icon_preview_url) {
        const img = document.createElement("img");
        img.src = prof.icon_preview_url;
        img.alt = prof.name;
        thumb.appendChild(img);
      } else {
        thumb.textContent = "Sin PNG";
      }

      const meta = document.createElement("div");
      meta.className = "profile-item-meta";

      const nameInp = document.createElement("input");
      nameInp.type = "text";
      nameInp.value = prof.name;

      const iconInp = document.createElement("input");
      iconInp.type = "text";
      iconInp.placeholder = "Ruta del icono .png";
      iconInp.value = prof.icon_path || "";

      const sub = document.createElement("small");
      sub.className = "muted";
      sub.textContent = `Muestras de voz entrenadas: ${prof.sample_count}`;

      meta.appendChild(nameInp);
      meta.appendChild(iconInp);
      meta.appendChild(sub);

      const actions = document.createElement("div");
      actions.className = "profile-item-actions";

      if (prof.sample_url) {
        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.className = "btn btn-secondary btn-sm";
        playBtn.textContent = "▶ Voz";
        playBtn.addEventListener("click", () => playSampleClip(prof.sample_url, playBtn));
        actions.appendChild(playBtn);
      }

      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "btn btn-primary btn-sm";
      saveBtn.textContent = "Guardar";
      saveBtn.addEventListener("click", async () => {
        try {
          const res = await fetch(`/api/profiles/${prof.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: nameInp.value.trim(), icon_path: iconInp.value.trim() }),
          });
          if (!res.ok) throw new Error("No se pudo actualizar el perfil.");
          await loadProfiles();
          showToast("Perfil actualizado.");
        } catch (err) {
          showToast(err.message, true);
        }
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger btn-sm";
      delBtn.textContent = "Eliminar";
      delBtn.addEventListener("click", async () => {
        try {
          const res = await fetch(`/api/profiles/${prof.id}`, { method: "DELETE" });
          if (!res.ok) throw new Error("No se pudo eliminar.");
          await loadProfiles();
          showToast("Perfil eliminado.");
        } catch (err) {
          showToast(err.message, true);
        }
      });

      actions.appendChild(saveBtn);
      actions.appendChild(delBtn);

      row.appendChild(thumb);
      row.appendChild(meta);
      row.appendChild(actions);
      profilesList.appendChild(row);
    });
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Init
  loadSystemInfo();
  loadProfiles();
  loadRecentJobs();
})();
