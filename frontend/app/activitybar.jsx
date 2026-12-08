"use client";

// Shows that the app is working: a thin bar for any wait, and a card that names the long
// ones and counts the seconds. What is running comes from activity.js.
import { useEffect, useReducer } from "react";
import { anyRunning, subscribe, visible } from "./activity.js";

const TICK_MS = 250; // our starting point: often enough for the delay and the seconds to look right

export default function ActivityBar() {
  const [, redraw] = useReducer((n) => n + 1, 0);
  useEffect(() => {
    const id = setInterval(() => { if (anyRunning()) redraw(); }, TICK_MS);
    const stop = subscribe(redraw);
    return () => { clearInterval(id); stop(); };
  }, []);

  const { bar, card } = visible();
  return (
    <>
      {bar && <div className="activity-bar" aria-hidden="true"><i /></div>}
      {/* always in the page, so a screen reader notices when the card appears */}
      <div role="status">
        {card && (
          <div className="activity-card">
            <span className="mp-spin" aria-hidden="true" />
            <div>
              <b>{card.title}</b>
              {card.note && <p>{card.note}</p>}
            </div>
            <span className="prep-time" aria-hidden="true">{card.seconds} s</span>
          </div>
        )}
      </div>
    </>
  );
}
