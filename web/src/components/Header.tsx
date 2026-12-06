import type { Dict, Lang } from "../i18n";

export type AppTab = "player" | "map";

interface HeaderProps {
  lang: Lang;
  onChangeLang: (lang: Lang) => void;
  activeTab: AppTab;
  onChangeTab: (tab: AppTab) => void;
  dict: Dict;
}

export function Header({ lang, onChangeLang, activeTab, onChangeTab, dict }: HeaderProps) {
  const tabs: { id: AppTab; label: string }[] = [
    { id: "player", label: dict.tabPlayer },
    { id: "map", label: dict.tabMap },
  ];

  return (
    <header className="site-header">
      <div className="header-inner">
        <div>
          <h1 className="brand-title">
            <span className="brand-mark" aria-hidden="true">
              〒
            </span>
            <span>{dict.siteTitle}</span>
          </h1>
        </div>

        <div className="header-actions">
          <div className="pill-group" aria-label="Language switcher">
            <button
              type="button"
              className={`pill-btn ${lang === "ja" ? "active" : ""}`}
              aria-pressed={lang === "ja"}
              onClick={() => onChangeLang("ja")}
            >
              日本語
            </button>
            <button
              type="button"
              className={`pill-btn ${lang === "en" ? "active" : ""}`}
              aria-pressed={lang === "en"}
              onClick={() => onChangeLang("en")}
            >
              English
            </button>
          </div>
        </div>
      </div>

      <nav className="nav-tabs" aria-label="Primary navigation">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`nav-tab ${activeTab === tab.id ? "active" : ""}`}
            aria-current={activeTab === tab.id ? "page" : undefined}
            onClick={() => onChangeTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>
    </header>
  );
}
