/**
 * CLA Credit Decision Pipeline — Frontend utilities
 *
 * Handles:
 *   - Example applicant quick-fill (preset buttons)
 *   - Live utilisation colour hint on the UTL field
 *   - Animate the probability bar on result page load
 */

/* ── Example applicants ─────────────────────────────────────────── */

const EXAMPLES = {
  strong: {
    AGE: 35, INC: 6500, ED: 4, MOB: 60,
    OATL: 3, UTL: 0.12, AL: 2000, OWN: 1, DEL: 0, NSF: 0
  },
  borderline: {
    AGE: 28, INC: 3200, ED: 2, MOB: 18,
    OATL: 1, UTL: 0.55, AL: 600, OWN: 0, DEL: 1, NSF: 0
  },
  risky: {
    AGE: 21, INC: 1100, ED: 1, MOB: 0,
    OATL: 0, UTL: 0.92, AL: 0, OWN: 0, DEL: 5, NSF: 3
  }
};

/**
 * Fill the application form with a preset example.
 * @param {string} key - "strong" | "borderline" | "risky"
 */
function fillExample(key) {
  const data = EXAMPLES[key];
  if (!data) return;

  Object.entries(data).forEach(([field, value]) => {
    const el = document.getElementById("field-" + field);
    if (el) {
      el.value = value;
      // Trigger change so live hints update
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }
  });

  // Scroll to the form gracefully
  const form = document.getElementById("credit-form");
  if (form) {
    form.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

/* ── UTL live colour hint ───────────────────────────────────────── */

function applyUtlHint(input) {
  const val = parseFloat(input.value);
  input.style.borderColor = "";
  if (isNaN(val)) return;
  if (val > 0.70) {
    input.style.borderColor = "#DC2626";  /* red   */
  } else if (val > 0.40) {
    input.style.borderColor = "#D97706";  /* amber */
  } else {
    input.style.borderColor = "#059669";  /* green */
  }
}

/* ── Probability bar animation on result page ───────────────────── */

function animateProbBar() {
  const fill = document.querySelector(".prob-bar-fill");
  if (!fill) return;
  const target = fill.getAttribute("data-width") || fill.style.width;
  fill.style.width = "0%";
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      fill.style.width = target;
    });
  });
}

/* ── DOMContentLoaded init ──────────────────────────────────────── */

document.addEventListener("DOMContentLoaded", () => {
  // UTL live hint
  const utlInput = document.getElementById("field-UTL");
  if (utlInput) {
    utlInput.addEventListener("input", () => applyUtlHint(utlInput));
  }

  // Probability bar entrance animation
  animateProbBar();

  // Preset button keyboard accessibility: allow Enter / Space
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        btn.click();
      }
    });
  });

  // Form: disable submit while submitting (prevent double-clicks)
  const form = document.getElementById("credit-form");
  if (form) {
    form.addEventListener("submit", () => {
      const btn = form.querySelector(".submit-btn");
      if (btn) {
        btn.disabled = true;
        btn.textContent = "Evaluating…";
      }
    });
  }
});
