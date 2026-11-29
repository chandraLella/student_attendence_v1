/* Multi-select for sections: a student can belong to several (core class + subject groups). */
import type { Section } from "../api/types";

export function SectionPicker({ sections, value, onChange }: { sections: Section[]; value: number[]; onChange: (ids: number[]) => void }) {
  if (!sections.length) return <span className="muted small">No sections yet. Create them under Sections.</span>;
  const on = new Set(value);
  return (
    <div className="pick-list">
      {sections.map((s) => (
        <label className={`pick ${on.has(s.id) ? "on" : ""}`} key={s.id}>
          <input type="checkbox" checked={on.has(s.id)}
            onChange={(e) => onChange(e.target.checked ? [...value, s.id] : value.filter((x) => x !== s.id))} />
          {s.name}
        </label>
      ))}
    </div>
  );
}

export const SectionChips = ({ names }: { names: string[] }) =>
  names.length ? <span className="chips">{names.map((n) => <span className="chip" key={n}>{n}</span>)}</span> : <span className="faint">None</span>;
