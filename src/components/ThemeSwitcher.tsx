import React, { useEffect, useState } from 'react';
import { Sun, Moon } from 'lucide-react';
import { useLanguage } from '../locales';
import styles from './ThemeSwitcher.module.css';

export type ModuleTheme = 'light' | 'dark';

const STORAGE_KEY = 'cheat_clip_module_theme';

export const getStoredModuleTheme = (): ModuleTheme => {
  if (typeof window === 'undefined') return 'light';
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'dark') return 'dark';
    return 'light';
  } catch {
    return 'light';
  }
};

export const applyModuleTheme = (theme: ModuleTheme): void => {
  if (typeof document === 'undefined') return;
  if (theme === 'dark') {
    document.documentElement.dataset.moduleTheme = 'dark';
  } else {
    delete document.documentElement.dataset.moduleTheme;
  }
};

export const ThemeSwitcher: React.FC = () => {
  const { t } = useLanguage();
  const [theme, setTheme] = useState<ModuleTheme>(getStoredModuleTheme);

  useEffect(() => {
    applyModuleTheme(theme);
  }, [theme]);

  useEffect(() => {
    const handleStorageChange = (e: StorageEvent) => {
      if (e.key === STORAGE_KEY) {
        const next: ModuleTheme = e.newValue === 'dark' ? 'dark' : 'light';
        setTheme(next);
        applyModuleTheme(next);
      }
    };
    window.addEventListener('storage', handleStorageChange);
    return () => window.removeEventListener('storage', handleStorageChange);
  }, []);

  const handleSelect = (next: ModuleTheme) => {
    setTheme(next);
    applyModuleTheme(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage failures in private browsing
    }
  };

  return (
    <div
      className={styles.switcher}
      role="group"
      aria-label={t.header.themeSwitcherLabel}
    >
      <button
        type="button"
        onClick={() => handleSelect('light')}
        className={`${styles.btn} ${styles.btnLight} ${theme === 'light' ? styles.activeLight : ''}`}
        title={t.header.themeLightTooltip}
        aria-pressed={theme === 'light'}
      >
        <Sun size={14} strokeWidth={2.3} className={styles.iconSun} aria-hidden="true" />
        <span>{t.header.themeLight}</span>
      </button>

      <button
        type="button"
        onClick={() => handleSelect('dark')}
        className={`${styles.btn} ${styles.btnDark} ${theme === 'dark' ? styles.activeDark : ''}`}
        title={t.header.themeDarkTooltip}
        aria-pressed={theme === 'dark'}
      >
        <Moon size={14} strokeWidth={2.3} className={styles.iconMoon} aria-hidden="true" />
        <span>{t.header.themeDark}</span>
      </button>
    </div>
  );
};
