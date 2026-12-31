import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

interface ActionItem {
  id: string;
  text: string;
  owner: string;
  done: boolean;
}

interface ActionItemsProps {
  items: ActionItem[];
  onToggle: (id: string) => void;
}

function ActionItems({ items, onToggle }: ActionItemsProps) {
  if (items.length === 0) {
    return <p role="status">No action items</p>;
  }
  const openCount = items.filter((item) => !item.done).length;
  return (
    <section aria-label="Action items">
      <p>{openCount} open</p>
      <ul>
        {items.map((item) => (
          <li key={item.id}>
            <label>
              <input
                type="checkbox"
                checked={item.done}
                onChange={() => onToggle(item.id)}
              />
              <span>{item.text}</span>
              <span>({item.owner})</span>
            </label>
          </li>
        ))}
      </ul>
    </section>
  );
}

describe("ActionItems", () => {
  const items: ActionItem[] = [
    { id: "a1", text: "Send Q3 deck", owner: "Alice", done: false },
    { id: "a2", text: "Update roadmap", owner: "Bob", done: true },
  ];

  it("renders empty state when there are no action items", () => {
    render(<ActionItems items={[]} onToggle={vi.fn()} />);
    expect(screen.getByRole("status")).toHaveTextContent("No action items");
  });

  it("shows open item count and reflects checkbox states", () => {
    render(<ActionItems items={items} onToggle={vi.fn()} />);
    expect(screen.getByText("1 open")).toBeInTheDocument();
    const boxes = screen.getAllByRole("checkbox");
    expect(boxes[0]).not.toBeChecked();
    expect(boxes[1]).toBeChecked();
  });

  it("invokes onToggle with the item id when toggled", () => {
    const onToggle = vi.fn();
    render(<ActionItems items={items} onToggle={onToggle} />);
    fireEvent.click(screen.getAllByRole("checkbox")[0]);
    expect(onToggle).toHaveBeenCalledTimes(1);
    expect(onToggle).toHaveBeenCalledWith("a1");
  });
});
