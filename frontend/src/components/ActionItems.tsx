import React, { useState } from "react";
import type { ActionItem, Priority } from "../types";

export interface ActionItemsProps {
  items: ActionItem[];
  onToggleDone: (item: ActionItem) => void;
  onAdd?: (title: string, owner: string, priority: Priority) => void;
}

export const ActionItems: React.FC<ActionItemsProps> = ({ items, onToggleDone, onAdd }) => {
  const [title, setTitle] = useState("");
  const [owner, setOwner] = useState("unassigned");
  const [priority, setPriority] = useState<Priority>("medium");

  const handleAdd = (event: React.FormEvent) => {
    event.preventDefault();
    if (!title.trim() || !onAdd) return;
    onAdd(title.trim(), owner.trim() || "unassigned", priority);
    setTitle("");
  };

  return (
    <section className="action-items" aria-label="Action Items">
      <h3>Action Items</h3>
      {onAdd && (
        <form onSubmit={handleAdd} className="action-add-form">
          <input
            type="text"
            aria-label="New action item"
            placeholder="Add action item..."
            value={title}
            onChange={(e) => setTitle(e.target.value)}
          />
          <input
            type="text"
            aria-label="Action owner"
            placeholder="Owner"
            value={owner}
            onChange={(e) => setOwner(e.target.value)}
          />
          <select
            aria-label="Action priority"
            value={priority}
            onChange={(e) => setPriority(e.target.value as Priority)}
          >
            <option value="low">low</option>
            <option value="medium">medium</option>
            <option value="high">high</option>
          </select>
          <button type="submit">Add</button>
        </form>
      )}
      {items.length === 0 ? (
        <p className="action-items-empty">No action items yet.</p>
      ) : (
        <ul className="action-items-list">
          {items.map((item) => {
            const done = item.status === "done";
            return (
              <li key={item.id} className={done ? "action-item done" : "action-item"}>
                <label>
                  <input
                    type="checkbox"
                    checked={done}
                    onChange={() => onToggleDone(item)}
                  />
                  <span className="action-title">{item.title}</span>
                </label>
                <span className="action-meta">
                  {item.owner} · {item.priority}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
};
