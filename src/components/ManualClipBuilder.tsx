import React, { useEffect, useMemo, useState } from 'react';
import { Flame, Play, Plus, Scissors, Sparkles, ChevronDown, ChevronUp, Trash2, Clock } from 'lucide-react';
import { useLanguage } from '../locales';
import type { HeatmapPoint, TranscriptLine, ViralClip } from '../types';
import {
  buildManualClipObject,
  computeRangeRetentionStats,
  extractTopRetentionPeaks,
  formatClockTime,
  generateClipsFromRetentionPeaks,
  generateSequentialManualClips,
  parseFlexibleTime,
} from '../utils/manualClipUtils';

interface ManualClipBuilderProps {
  duration: number;
  heatmap: HeatmapPoint[];
  transcript?: TranscriptLine[];
  currentTime: number;
  existingClipCount: number;
  markedCount: number;
  isManualSession: boolean;
  defaultDurationSec?: number;
  onSeek: (seconds: number) => void;
  onPreviewRange: (clip: ViralClip) => void;
  onPreviewHighlightChange?: (range: { start_time: number; end_time: number } | null) => void;
  onAddClips: (clips: ViralClip[]) => void;
  onClearAllClips?: () => void;
  onOpenClipper?: () => void;
  onNotify?: (message: string) => void;
}

type BuilderTab = 'single' | 'batch';
type BatchStrategy = 'peaks' | 'sequential';
type BatchDurationChoice = 30 | 60 | 120 | 180 | 'custom' | 'split_equal';

export const ManualClipBuilder: React.FC<ManualClipBuilderProps> = ({
  duration,
  heatmap,
  transcript = [],
  currentTime,
  existingClipCount,
  markedCount,
  isManualSession,
  defaultDurationSec = 60,
  onSeek,
  onPreviewRange,
  onPreviewHighlightChange,
  onAddClips,
  onClearAllClips,
  onOpenClipper,
  onNotify,
}) => {
  const { t } = useLanguage();
  const hasHeatmap = Boolean(heatmap && heatmap.length > 0);
  const safeVideoDuration = duration > 0 ? Math.floor(duration) : 300;
  const initialPreset = [30, 60, 120, 180].includes(defaultDurationSec) ? defaultDurationSec : 60;

  const [isExpanded, setIsExpanded] = useState<boolean>(isManualSession);
  const [activeTab, setActiveTab] = useState<BuilderTab>('single');

  // Single Clip builder state
  const [singleTitle, setSingleTitle] = useState<string>('');
  const [singleStartStr, setSingleStartStr] = useState<string>('0:00');
  const [singleEndStr, setSingleEndStr] = useState<string>(() =>
    formatClockTime(Math.min(safeVideoDuration, initialPreset))
  );
  const [singleQuickDur, setSingleQuickDur] = useState<number>(initialPreset);

  // Batch / Auto-Split builder state
  const [batchStrategy, setBatchStrategy] = useState<BatchStrategy>(hasHeatmap ? 'peaks' : 'sequential');
  const [batchCount, setBatchCount] = useState<number>(3);
  const [batchDurChoice, setBatchDurChoice] = useState<BatchDurationChoice>(initialPreset as BatchDurationChoice);
  const [batchCustomSec, setBatchCustomSec] = useState<number>(90);
  const [batchFromStr, setBatchFromStr] = useState<string>('0:00');
  const [batchToStr, setBatchToStr] = useState<string>(() => formatClockTime(safeVideoDuration));

  useEffect(() => {
    setIsExpanded(isManualSession);
  }, [isManualSession]);

  useEffect(() => {
    setBatchStrategy(hasHeatmap ? 'peaks' : 'sequential');
  }, [hasHeatmap]);

  useEffect(() => {
    setBatchFromStr('0:00');
    setBatchToStr(formatClockTime(safeVideoDuration));
    setSingleStartStr('0:00');
    setSingleEndStr(formatClockTime(Math.min(safeVideoDuration, initialPreset)));
  }, [duration, initialPreset, safeVideoDuration]);

  const topPeaks = useMemo(() => {
    const spacing = Math.max(20, Math.min(45, Math.floor(safeVideoDuration / 14)));
    return extractTopRetentionPeaks(heatmap, safeVideoDuration, 8, spacing, 0, safeVideoDuration);
  }, [heatmap, safeVideoDuration]);

  const parsedSingleStart = parseFlexibleTime(singleStartStr);
  const parsedSingleEnd = parseFlexibleTime(singleEndStr);
  const isSingleValid =
    parsedSingleStart !== null &&
    parsedSingleEnd !== null &&
    parsedSingleStart >= 0 &&
    parsedSingleEnd > parsedSingleStart + 1 &&
    parsedSingleStart < safeVideoDuration;

  const clampedSingleEnd =
    parsedSingleEnd !== null ? Math.min(safeVideoDuration, parsedSingleEnd) : 0;

  const singleRetention = useMemo(() => {
    if (!isSingleValid || parsedSingleStart === null) return null;
    return computeRangeRetentionStats(parsedSingleStart, clampedSingleEnd, heatmap);
  }, [isSingleValid, parsedSingleStart, clampedSingleEnd, heatmap]);

  useEffect(() => {
    if (!onPreviewHighlightChange) return;
    if (isExpanded && activeTab === 'single' && isSingleValid && parsedSingleStart !== null) {
      onPreviewHighlightChange({ start_time: parsedSingleStart, end_time: clampedSingleEnd });
    } else {
      onPreviewHighlightChange(null);
    }
  }, [isExpanded, activeTab, isSingleValid, parsedSingleStart, clampedSingleEnd, onPreviewHighlightChange]);

  const handleSelectPeak = (peakTime: number) => {
    onSeek(peakTime);
    setActiveTab('single');
    setIsExpanded(true);
    const leadIn = Math.min(10, Math.round(singleQuickDur * 0.2));
    const startSec = Math.max(0, Math.floor(peakTime - leadIn));
    const endSec = Math.min(safeVideoDuration, startSec + singleQuickDur);
    setSingleStartStr(formatClockTime(startSec));
    setSingleEndStr(formatClockTime(endSec));
  };

  const applyQuickDurationFromStart = (secs: number) => {
    setSingleQuickDur(secs);
    const startSec = parsedSingleStart !== null && parsedSingleStart >= 0 ? parsedSingleStart : Math.floor(currentTime);
    const clampedStart = Math.min(Math.max(0, startSec), Math.max(0, safeVideoDuration - 2));
    const nextEnd = Math.min(safeVideoDuration, clampedStart + secs);
    setSingleStartStr(formatClockTime(clampedStart));
    setSingleEndStr(formatClockTime(nextEnd));
  };

  const handleSetSingleFromPlayer = (target: 'start' | 'end') => {
    const pos = Math.max(0, Math.min(safeVideoDuration, Math.floor(currentTime)));
    if (target === 'start') {
      setSingleStartStr(formatClockTime(pos));
      if (parsedSingleEnd === null || parsedSingleEnd <= pos + 1) {
        setSingleEndStr(formatClockTime(Math.min(safeVideoDuration, pos + singleQuickDur)));
      }
    } else {
      setSingleEndStr(formatClockTime(pos));
    }
  };

  const handlePreviewSingle = () => {
    if (!isSingleValid || parsedSingleStart === null) return;
    const tempClip = buildManualClipObject({
      startTime: parsedSingleStart,
      endTime: clampedSingleEnd,
      title: singleTitle.trim() || t.manual.defaultClipTitle(existingClipCount + 1),
      clipIndex: existingClipCount + 1,
      duration: safeVideoDuration,
      heatmap,
      transcript,
      captionPrefix: t.manual.captionHighlightPrefix,
    });
    onPreviewRange(tempClip);
  };

  const handleAddSingleClip = () => {
    if (!isSingleValid || parsedSingleStart === null) return;
    const nextIndex = existingClipCount + 1;
    const newClip = buildManualClipObject({
      startTime: parsedSingleStart,
      endTime: clampedSingleEnd,
      title: singleTitle.trim() || t.manual.defaultClipTitle(nextIndex),
      clipIndex: nextIndex,
      duration: safeVideoDuration,
      heatmap,
      transcript,
      captionPrefix: t.manual.captionHighlightPrefix,
    });
    onAddClips([newClip]);
    setSingleTitle('');
    onNotify?.(t.manual.addedClipToast(newClip.title));
  };

  const resolvedBatchDurationSec =
    batchDurChoice === 'custom'
      ? Math.max(5, batchCustomSec || 60)
      : batchDurChoice === 'split_equal'
        ? 60
        : batchDurChoice;

  const parsedBatchFrom = Math.max(0, parseFlexibleTime(batchFromStr) ?? 0);
  const parsedBatchToRaw = parseFlexibleTime(batchToStr);
  const parsedBatchTo =
    parsedBatchToRaw !== null && parsedBatchToRaw > parsedBatchFrom
      ? Math.min(safeVideoDuration, parsedBatchToRaw)
      : safeVideoDuration;
  const safeBatchCount = Math.max(1, Math.min(30, Math.floor(batchCount || 1)));

  const handleGenerateBatchClips = () => {
    if (parsedBatchTo <= parsedBatchFrom + 2) {
      onNotify?.(t.manual.noSeqGeneratedWarn);
      return;
    }

    let generated: ViralClip[] = [];
    if (batchStrategy === 'peaks' && hasHeatmap) {
      generated = generateClipsFromRetentionPeaks({
        count: safeBatchCount,
        clipDurationSec: resolvedBatchDurationSec,
        rangeStart: parsedBatchFrom,
        rangeEnd: parsedBatchTo,
        totalDuration: safeVideoDuration,
        heatmap,
        transcript,
        startingIndex: existingClipCount + 1,
        titlePrefix: t.manual.peakClipTitlePrefix,
      });
      if (generated.length === 0) {
        onNotify?.(t.manual.noPeaksGeneratedWarn);
        return;
      }
    } else {
      const seqMode = batchDurChoice === 'split_equal' ? 'split_equal' : 'fixed_step';
      generated = generateSequentialManualClips({
        mode: seqMode,
        count: safeBatchCount,
        clipDurationSec: resolvedBatchDurationSec,
        rangeStart: parsedBatchFrom,
        rangeEnd: parsedBatchTo,
        totalDuration: safeVideoDuration,
        heatmap,
        transcript,
        startingIndex: existingClipCount + 1,
        titlePrefix: t.manual.seqClipTitlePrefix,
      });
      if (generated.length === 0) {
        onNotify?.(t.manual.noSeqGeneratedWarn);
        return;
      }
    }

    onAddClips(generated);
    onNotify?.(t.manual.addedBatchToast(generated.length));
  };

  const inputStyle: React.CSSProperties = {
    width: '100%',
    padding: '0.45rem 0.65rem',
    fontSize: '0.82rem',
    borderRadius: 'var(--radius-sm)',
    border: '1.5px solid var(--border-color, #cbd5e1)',
    background: 'var(--bg-input, #ffffff)',
    color: 'var(--text-primary)',
    fontFamily: 'var(--font-mono)',
  };

  const chipBtnStyle = (active: boolean): React.CSSProperties => ({
    padding: '0.32rem 0.65rem',
    fontSize: '0.74rem',
    fontWeight: 700,
    borderRadius: 'var(--radius-sm)',
    cursor: 'pointer',
    border: active ? '1.5px solid var(--primary)' : '1.5px solid var(--border-color, #cbd5e1)',
    background: active ? 'var(--primary)' : 'var(--bg-item, #ffffff)',
    color: active ? '#ffffff' : 'var(--text-primary)',
    transition: 'all 0.15s ease',
  });

  if (!isExpanded) {
    return (
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '0.6rem',
          padding: '0.65rem 0.9rem',
          borderRadius: 'var(--radius-md)',
          background: 'var(--bg-module, #e8eef6)',
          border: '1.5px dashed var(--module-border, #bcc8d7)',
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8rem', fontWeight: 700, color: 'var(--module-text-primary)' }}>
          <Scissors size={14} color="var(--primary)" />
          <span>{t.manual.builderTitle}</span>
        </div>
        <button
          type="button"
          onClick={() => setIsExpanded(true)}
          style={{
            padding: '0.35rem 0.8rem',
            fontSize: '0.76rem',
            fontWeight: 700,
            borderRadius: 'var(--radius-sm)',
            background: '#0891b2',
            border: '1.5px solid #0e7490',
            color: '#ffffff',
            cursor: 'pointer',
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.35rem',
          }}
        >
          <Plus size={13} />
          {t.manual.toggleOpenBtn}
          <ChevronDown size={13} />
        </button>
      </div>
    );
  }

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '0.85rem',
        padding: '1rem',
        borderRadius: 'var(--radius-md)',
        background: 'var(--bg-module, #e8eef6)',
        border: '1.5px solid var(--module-border, #bcc8d7)',
        boxShadow: '0 3px 12px rgba(15, 23, 42, 0.07)',
      }}
    >
      {/* Header Row */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
          <Scissors size={15} color="#0891b2" />
          <strong style={{ fontSize: '0.9rem', color: 'var(--module-text-primary)', letterSpacing: '0.02em' }}>
            {t.manual.builderTitle}
          </strong>
          <span
            style={{
              fontSize: '0.68rem',
              fontWeight: 800,
              padding: '0.12rem 0.45rem',
              borderRadius: '4px',
              background: 'var(--badge-info-bg, #e0f2fe)',
              border: '1px solid var(--badge-info-border, #7dd3fc)',
              color: 'var(--badge-info-text, #0369a1)',
            }}
          >
            {t.manual.noApiBadge}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
          <span
            style={{
              fontSize: '0.72rem',
              fontFamily: 'var(--font-mono)',
              fontWeight: 700,
              color: 'var(--module-text-secondary)',
              background: 'var(--bg-input, #ffffff)',
              padding: '0.2rem 0.5rem',
              borderRadius: '4px',
              border: '1px solid var(--border-color, #cbd5e1)',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.3rem',
            }}
          >
            <Clock size={11} />
            {t.manual.playerTimeNow(formatClockTime(currentTime))}
          </span>
          {existingClipCount > 0 && onClearAllClips && (
            <button
              type="button"
              onClick={onClearAllClips}
              title={t.manual.clearAllManualBtn}
              style={{
                padding: '0.24rem 0.55rem',
                fontSize: '0.72rem',
                fontWeight: 700,
                borderRadius: '4px',
                background: 'var(--badge-error-soft-bg, #fff1f2)',
                border: '1px solid var(--badge-error-soft-border, #fecdd3)',
                color: 'var(--badge-error-text, #e11d48)',
                cursor: 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.25rem',
              }}
            >
              <Trash2 size={11} />
              {t.manual.clearAllManualBtn}
            </button>
          )}
          <button
            type="button"
            onClick={() => setIsExpanded(false)}
            style={{
              padding: '0.24rem 0.5rem',
              fontSize: '0.72rem',
              fontWeight: 600,
              borderRadius: '4px',
              background: 'var(--bg-item, #ffffff)',
              border: '1px solid var(--border-color, #cbd5e1)',
              color: 'var(--text-secondary)',
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.2rem',
            }}
          >
            {t.manual.toggleCloseBtn}
            <ChevronUp size={12} />
          </button>
        </div>
      </div>

      {/* Top Retention Peaks Quick Shortcuts */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '0.4rem',
          padding: '0.6rem 0.75rem',
          borderRadius: 'var(--radius-sm)',
          background: 'var(--bg-surface-elevated, #ffffff)',
          border: '1px solid var(--border-color, #cbd5e1)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', fontSize: '0.74rem', fontWeight: 700, color: 'var(--module-text-secondary)' }}>
          <Flame size={13} color="#f59e0b" />
          <span>{t.manual.peaksTitle}</span>
        </div>
        {topPeaks.length > 0 ? (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
            {topPeaks.map((pk, i) => (
              <button
                key={`peak-chip-${i}`}
                type="button"
                onClick={() => handleSelectPeak(pk.peakTime)}
                style={{
                  padding: '0.24rem 0.55rem',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  fontFamily: 'var(--font-mono)',
                  borderRadius: '999px',
                  background: pk.valuePct >= 80 ? 'var(--badge-success-bg, #dcfce7)' : 'var(--badge-warning-bg, #fef3c7)',
                  border: `1px solid ${pk.valuePct >= 80 ? 'var(--badge-success-border, #86efac)' : 'var(--badge-warning-border, #fcd34d)'}`,
                  color: pk.valuePct >= 80 ? 'var(--badge-success-text, #166534)' : 'var(--badge-warning-text, #92400e)',
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '0.3rem',
                }}
              >
                <span>#{i + 1}</span>
                <span>{formatClockTime(pk.peakTime)}</span>
                <span>({pk.valuePct}%)</span>
              </button>
            ))}
          </div>
        ) : (
          <span style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>{t.manual.peaksEmpty}</span>
        )}
      </div>

      {/* Mode Switch Tabs: Single Clip vs Batch / Auto-Split */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.4rem', background: 'var(--bg-input, #ffffff)', padding: '3px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color, #cbd5e1)' }}>
        <button
          type="button"
          onClick={() => setActiveTab('single')}
          style={{
            padding: '0.45rem 0.6rem',
            fontSize: '0.77rem',
            fontWeight: 800,
            borderRadius: '5px',
            border: 'none',
            cursor: 'pointer',
            background: activeTab === 'single' ? '#7c3aed' : 'transparent',
            color: activeTab === 'single' ? '#ffffff' : 'var(--text-secondary)',
          }}
        >
          {t.manual.tabSingle}
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('batch')}
          style={{
            padding: '0.45rem 0.6rem',
            fontSize: '0.77rem',
            fontWeight: 800,
            borderRadius: '5px',
            border: 'none',
            cursor: 'pointer',
            background: activeTab === 'batch' ? '#0891b2' : 'transparent',
            color: activeTab === 'batch' ? '#ffffff' : 'var(--text-secondary)',
          }}
        >
          <Sparkles size={12} style={{ verticalAlign: '-1px', marginRight: '4px' }} />
          {t.manual.tabBatch}
        </button>
      </div>

      {/* Sub-Tab 1: Single Clip Creator */}
      {activeTab === 'single' ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.73rem', fontWeight: 700, color: 'var(--module-text-secondary)', marginBottom: '0.25rem' }}>
              {t.manual.clipTitleLabel}
            </label>
            <input
              type="text"
              value={singleTitle}
              onChange={(e) => setSingleTitle(e.target.value)}
              placeholder={t.manual.clipTitlePlaceholder(existingClipCount + 1)}
              style={{ ...inputStyle, fontFamily: 'var(--font-sans)' }}
            />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.6rem' }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.25rem' }}>
                <label style={{ fontSize: '0.73rem', fontWeight: 700, color: 'var(--module-text-secondary)' }}>
                  {t.manual.startLabel}
                </label>
                <button
                  type="button"
                  onClick={() => handleSetSingleFromPlayer('start')}
                  style={{ fontSize: '0.68rem', fontWeight: 700, padding: '0.1rem 0.4rem', borderRadius: '4px', border: '1px solid var(--border-color)', background: 'var(--bg-item, #fff)', color: 'var(--primary)', cursor: 'pointer' }}
                >
                  {t.manual.usePlayerBtn}
                </button>
              </div>
              <input
                type="text"
                value={singleStartStr}
                onChange={(e) => setSingleStartStr(e.target.value)}
                placeholder="0:00"
                style={inputStyle}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.25rem' }}>
                <label style={{ fontSize: '0.73rem', fontWeight: 700, color: 'var(--module-text-secondary)' }}>
                  {t.manual.endLabel}
                </label>
                <button
                  type="button"
                  onClick={() => handleSetSingleFromPlayer('end')}
                  style={{ fontSize: '0.68rem', fontWeight: 700, padding: '0.1rem 0.4rem', borderRadius: '4px', border: '1px solid var(--border-color)', background: 'var(--bg-item, #fff)', color: 'var(--primary)', cursor: 'pointer' }}
                >
                  {t.manual.usePlayerBtn}
                </button>
              </div>
              <input
                type="text"
                value={singleEndStr}
                onChange={(e) => setSingleEndStr(e.target.value)}
                placeholder="1:00"
                style={inputStyle}
              />
            </div>
          </div>

          {/* Quick Duration Buttons */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '0.72rem', fontWeight: 600, color: 'var(--module-text-muted)' }}>
              {t.manual.quickDurLabel}
            </span>
            {[
              { sec: 30, label: t.manual.dur30s },
              { sec: 60, label: t.manual.dur1m },
              { sec: 120, label: t.manual.dur2m },
              { sec: 180, label: t.manual.dur3m },
            ].map((item) => (
              <button
                key={item.sec}
                type="button"
                onClick={() => applyQuickDurationFromStart(item.sec)}
                style={chipBtnStyle(singleQuickDur === item.sec && isSingleValid && parsedSingleStart !== null && Math.abs(clampedSingleEnd - parsedSingleStart - item.sec) <= 1)}
              >
                +{item.label}
              </button>
            ))}
          </div>

          {/* Live Duration + Retention Preview Bar */}
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: '0.4rem',
              padding: '0.5rem 0.7rem',
              borderRadius: 'var(--radius-sm)',
              background: isSingleValid ? 'var(--bg-surface-elevated, #ffffff)' : 'var(--badge-error-soft-bg, #fef2f2)',
              border: `1px solid ${isSingleValid ? 'var(--border-color, #cbd5e1)' : 'var(--badge-error-soft-border, #fecaca)'}`,
              fontSize: '0.75rem',
            }}
          >
            {isSingleValid && parsedSingleStart !== null ? (
              <>
                <span style={{ fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>
                  {t.manual.durationInfo(formatClockTime(clampedSingleEnd - parsedSingleStart))}
                </span>
                {singleRetention?.hasHeatmapData ? (
                  <span
                    style={{
                      fontWeight: 800,
                      color:
                        singleRetention.score >= 80
                          ? 'var(--badge-success-text, #15803d)'
                          : singleRetention.score >= 55
                            ? 'var(--badge-info-text, #0369a1)'
                            : 'var(--badge-warning-text, #b45309)',
                    }}
                  >
                    {t.manual.retentionLive(singleRetention.avgPct, singleRetention.peakPct)}
                  </span>
                ) : (
                  <span style={{ color: 'var(--text-muted)' }}>{t.manual.retentionUnavailable}</span>
                )}
              </>
            ) : (
              <span style={{ color: 'var(--badge-error-text, #dc2626)', fontWeight: 600 }}>
                {t.manual.invalidRangeWarn}
              </span>
            )}
          </div>

          {/* Action Buttons */}
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <button
              type="button"
              onClick={handlePreviewSingle}
              disabled={!isSingleValid}
              style={{
                flex: '0 0 auto',
                padding: '0.5rem 0.9rem',
                fontSize: '0.78rem',
                fontWeight: 700,
                borderRadius: 'var(--radius-sm)',
                background: 'var(--bg-item, #ffffff)',
                border: '1.5px solid var(--border-color, #cbd5e1)',
                color: 'var(--text-primary)',
                cursor: isSingleValid ? 'pointer' : 'not-allowed',
                opacity: isSingleValid ? 1 : 0.55,
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.35rem',
              }}
            >
              <Play size={13} />
              {t.manual.previewRangeBtn}
            </button>
            <button
              type="button"
              onClick={handleAddSingleClip}
              disabled={!isSingleValid}
              style={{
                flex: 1,
                padding: '0.5rem 1rem',
                fontSize: '0.8rem',
                fontWeight: 800,
                borderRadius: 'var(--radius-sm)',
                background: '#7c3aed',
                border: '1.5px solid #6d28d9',
                color: '#ffffff',
                cursor: isSingleValid ? 'pointer' : 'not-allowed',
                opacity: isSingleValid ? 1 : 0.55,
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '0.35rem',
              }}
            >
              <Plus size={14} />
              {t.manual.addClipBtn}
            </button>
          </div>
        </div>
      ) : (
        /* Sub-Tab 2: Batch / Auto-Split Generator */
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.73rem', fontWeight: 700, color: 'var(--module-text-secondary)', marginBottom: '0.25rem' }}>
              {t.manual.strategyLabel}
            </label>
            <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
              <button
                type="button"
                disabled={!hasHeatmap}
                onClick={() => {
                  setBatchStrategy('peaks');
                  if (batchDurChoice === 'split_equal') setBatchDurChoice(60);
                }}
                style={{
                  ...chipBtnStyle(batchStrategy === 'peaks' && hasHeatmap),
                  opacity: hasHeatmap ? 1 : 0.45,
                  cursor: hasHeatmap ? 'pointer' : 'not-allowed',
                }}
              >
                {t.manual.strategyPeaks}
              </button>
              <button
                type="button"
                onClick={() => setBatchStrategy('sequential')}
                style={chipBtnStyle(batchStrategy === 'sequential')}
              >
                {t.manual.strategySequential}
              </button>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.25fr', gap: '0.65rem', alignItems: 'start' }}>
            <div>
              <label style={{ display: 'block', fontSize: '0.73rem', fontWeight: 700, color: 'var(--module-text-secondary)', marginBottom: '0.25rem' }}>
                {t.manual.clipCountLabel}
              </label>
              <div style={{ display: 'flex', gap: '0.3rem', alignItems: 'center' }}>
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={batchCount}
                  onChange={(e) => setBatchCount(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
                  style={{ ...inputStyle, width: '64px' }}
                />
                {[1, 3, 5, 10].map((n) => (
                  <button key={n} type="button" onClick={() => setBatchCount(n)} style={chipBtnStyle(batchCount === n)}>
                    {n}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.73rem', fontWeight: 700, color: 'var(--module-text-secondary)', marginBottom: '0.25rem' }}>
                {t.manual.perClipDurLabel}
              </label>
              <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap' }}>
                {[
                  { val: 30 as const, label: t.manual.dur30s },
                  { val: 60 as const, label: t.manual.dur1m },
                  { val: 120 as const, label: t.manual.dur2m },
                  { val: 180 as const, label: t.manual.dur3m },
                  { val: 'custom' as const, label: t.manual.customSecLabel },
                ].map((opt) => (
                  <button
                    key={String(opt.val)}
                    type="button"
                    onClick={() => setBatchDurChoice(opt.val)}
                    style={chipBtnStyle(batchDurChoice === opt.val)}
                  >
                    {opt.label}
                  </button>
                ))}
                {batchStrategy === 'sequential' && (
                  <button
                    type="button"
                    onClick={() => setBatchDurChoice('split_equal')}
                    style={chipBtnStyle(batchDurChoice === 'split_equal')}
                  >
                    {t.manual.splitEqualBtn}
                  </button>
                )}
              </div>
              {batchDurChoice === 'custom' && (
                <div style={{ marginTop: '0.35rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                  <input
                    type="number"
                    min={5}
                    max={1800}
                    value={batchCustomSec}
                    onChange={(e) => setBatchCustomSec(Math.max(5, Number(e.target.value) || 5))}
                    style={{ ...inputStyle, width: '90px' }}
                  />
                  <span style={{ fontSize: '0.74rem', color: 'var(--module-text-muted)' }}>sec ({formatClockTime(batchCustomSec)})</span>
                </div>
              )}
            </div>
          </div>

          {/* Range From -> To */}
          <div>
            <label style={{ display: 'block', fontSize: '0.73rem', fontWeight: 700, color: 'var(--module-text-secondary)', marginBottom: '0.25rem' }}>
              {t.manual.sourceRangeLabel}
            </label>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.6rem' }}>
              <div style={{ display: 'flex', gap: '0.3rem' }}>
                <input
                  type="text"
                  value={batchFromStr}
                  onChange={(e) => setBatchFromStr(e.target.value)}
                  placeholder={t.manual.rangeFromPlaceholder}
                  style={inputStyle}
                />
                <button
                  type="button"
                  onClick={() => setBatchFromStr(formatClockTime(currentTime))}
                  style={{ fontSize: '0.68rem', fontWeight: 700, padding: '0 0.45rem', borderRadius: '4px', border: '1px solid var(--border-color)', background: 'var(--bg-item, #fff)', color: 'var(--primary)', cursor: 'pointer', whiteSpace: 'nowrap' }}
                >
                  {t.manual.usePlayerBtn}
                </button>
              </div>
              <div style={{ display: 'flex', gap: '0.3rem' }}>
                <input
                  type="text"
                  value={batchToStr}
                  onChange={(e) => setBatchToStr(e.target.value)}
                  placeholder={t.manual.rangeToPlaceholder}
                  style={inputStyle}
                />
                <button
                  type="button"
                  onClick={() => setBatchToStr(formatClockTime(currentTime))}
                  style={{ fontSize: '0.68rem', fontWeight: 700, padding: '0 0.45rem', borderRadius: '4px', border: '1px solid var(--border-color)', background: 'var(--bg-item, #fff)', color: 'var(--primary)', cursor: 'pointer', whiteSpace: 'nowrap' }}
                >
                  {t.manual.usePlayerBtn}
                </button>
              </div>
            </div>
          </div>

          <div
            style={{
              padding: '0.5rem 0.7rem',
              borderRadius: 'var(--radius-sm)',
              background: 'var(--bg-surface-elevated, #ffffff)',
              border: '1px solid var(--border-color, #cbd5e1)',
              fontSize: '0.75rem',
              color: 'var(--text-secondary)',
              lineHeight: 1.4,
            }}
          >
            {batchStrategy === 'peaks' && hasHeatmap
              ? t.manual.batchSummaryPeaks(
                  safeBatchCount,
                  formatClockTime(resolvedBatchDurationSec),
                  formatClockTime(parsedBatchFrom),
                  formatClockTime(parsedBatchTo)
                )
              : batchDurChoice === 'split_equal'
                ? t.manual.batchSummarySplitEqual(
                    safeBatchCount,
                    formatClockTime(Math.max(1, (parsedBatchTo - parsedBatchFrom) / safeBatchCount)),
                    formatClockTime(parsedBatchFrom),
                    formatClockTime(parsedBatchTo)
                  )
                : t.manual.batchSummaryFixedStep(
                    safeBatchCount,
                    formatClockTime(resolvedBatchDurationSec),
                    formatClockTime(parsedBatchFrom),
                    formatClockTime(parsedBatchTo)
                  )}
          </div>

          <button
            type="button"
            onClick={handleGenerateBatchClips}
            style={{
              width: '100%',
              padding: '0.55rem 1rem',
              fontSize: '0.82rem',
              fontWeight: 800,
              borderRadius: 'var(--radius-sm)',
              background: '#0891b2',
              border: '1.5px solid #0e7490',
              color: '#ffffff',
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '0.35rem',
            }}
          >
            <Sparkles size={14} />
            {t.manual.generateBatchBtn(safeBatchCount)}
          </button>
        </div>
      )}

      {/* Quick shortcut to 03 AUTO CLIPPER once clips exist */}
      {existingClipCount > 0 && onOpenClipper && (
        <div style={{ borderTop: '1px solid var(--module-divider, rgba(0,0,0,0.08))', paddingTop: '0.65rem', display: 'flex', justifyContent: 'flex-end' }}>
          <button
            type="button"
            onClick={onOpenClipper}
            style={{
              padding: '0.45rem 0.95rem',
              fontSize: '0.78rem',
              fontWeight: 800,
              borderRadius: 'var(--radius-sm)',
              background: '#16a34a',
              border: '1.5px solid #15803d',
              color: '#ffffff',
              cursor: 'pointer',
            }}
          >
            {t.results.openAutoClipperCta(markedCount > 0 ? markedCount : existingClipCount)}
          </button>
        </div>
      )}
    </div>
  );
};

export default ManualClipBuilder;
