import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import {
  DEFAULT_CALIBRATION_TIERS,
  DemoNarrator,
  DemoReport,
  DemoTimeline,
  SKILL_PROFILES,
  buildPlaytestConfigUrl,
  createSeededRng,
  createStagnationWatchdog,
  getDifficultyMeta,
  installDemoCursor,
  startStaticServer,
  summarizePlaytestTrials,
  writePlaytestArtifacts,
  type PlaytestConfigSnapshot,
  type PlaytestLiveMetrics,
  type PlaytestTrialRecord,
  type SkillProfileName,
  type TrialOutcome,
} from "@cognotik/e2e-demo-kit";
import {
  DEMO_ROOT,
  harness,
  showIntroSplash,
  showOutroSplash,
} from "../fixtures/demoHarness.ts";

const PLAYTEST_DIR = path.join(DEMO_ROOT, "playtest");
const TRIALS_PER_TIER = Math.max(
  1,
  Number.parseInt(process.env.PLAYTEST_TRIALS ?? "3", 10) || 3,
);
const TIERS = (process.env.PLAYTEST_TIERS ?? DEFAULT_CALIBRATION_TIERS.join(","))
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);
const MAX_TRIAL_MS = Math.max(
  6_000,
  Number.parseInt(process.env.PLAYTEST_MAX_TRIAL_MS ?? "14000", 10) || 14_000,
);

const NARRATION = {
  intro:
    "Welcome to the Gemdoku difficulty calibration report. A fair Playwright solver deduces placements strictly from visible board clues using naked singles, hidden singles, and bounded deduction with human mistake rates.",
  grade3:
    "At Grade 3, a 4-by-4 jewel board with 10 clues lets elementary learners practice row, column, and box uniqueness.",
  normal:
    "At Grade 10 Normal, the classic 9-by-9 grid with 32 clues balances crisp deduction with multi-unit scanning.",
  insane:
    "At Insane difficulty, sparse 23-clue 9-by-9 grids demand deep candidate tracking and careful bifurcation.",
  outro:
    "All trial statistics, difficulty curves, and clickable configuration links are captured in the companion HTML report.",
} as const;

interface GemdokuVisibleState {
  size: number;
  boxRows: number;
  boxCols: number;
  mode: string;
  grid: number[];
  givens: number[];
  conflicts: number[];
  selectedCell: number;
  popoutOpen: boolean;
  cellPositions: Array<{ x: number; y: number }>;
}

function getCandidates(grid: number[], size: number, boxRows: number, boxCols: number, idx: number): number[] {
  const r = Math.floor(idx / size);
  const c = idx % size;
  const used = new Set<number>();
  for (let i = 0; i < size; i += 1) {
    const rv = grid[r * size + i];
    if (rv >= 0) used.add(rv);
    const cv = grid[i * size + c];
    if (cv >= 0) used.add(cv);
  }
  const br = Math.floor(r / boxRows) * boxRows;
  const bc = Math.floor(c / boxCols) * boxCols;
  for (let dr = 0; dr < boxRows; dr += 1) {
    for (let dc = 0; dc < boxCols; dc += 1) {
      const bv = grid[(br + dr) * size + (bc + dc)];
      if (bv >= 0) used.add(bv);
    }
  }
  const out: number[] = [];
  for (let v = 0; v < size; v += 1) {
    if (!used.has(v)) out.push(v);
  }
  return out;
}

/** Bounded pure-visible-board Sudoku backtracking solver (no peeking at hidden solution). */
function solveVisibleBoard(
  grid: number[],
  size: number,
  boxRows: number,
  boxCols: number,
  budget = { steps: 15_000 },
): number[] | null {
  const work = grid.slice();
  function dfs(): boolean {
    if (budget.steps <= 0) return false;
    budget.steps -= 1;

    let bestIdx = -1;
    let bestCands: number[] | null = null;
    for (let i = 0; i < work.length; i += 1) {
      if (work[i] >= 0) continue;
      const cands = getCandidates(work, size, boxRows, boxCols, i);
      if (cands.length === 0) return false;
      if (bestCands === null || cands.length < bestCands.length) {
        bestIdx = i;
        bestCands = cands;
        if (cands.length === 1) break;
      }
    }
    if (bestIdx < 0) return true;
    for (const v of bestCands!) {
      work[bestIdx] = v;
      if (dfs()) return true;
      work[bestIdx] = -1;
    }
    return false;
  }
  return dfs() ? work : null;
}

/** Pick next fair deduction from visible grid ONLY. */
function deduceNextMove(
  visible: GemdokuVisibleState,
  cachedSolved: number[] | null,
): { idx: number; val: number; solved?: number[] } | null {
  const { size, boxRows, boxCols, grid } = visible;

  // 1. Naked singles
  for (let i = 0; i < grid.length; i += 1) {
    if (grid[i] >= 0) continue;
    const cands = getCandidates(grid, size, boxRows, boxCols, i);
    if (cands.length === 1) {
      return { idx: i, val: cands[0] };
    }
  }

  // 2. Hidden singles in rows & columns
  for (let r = 0; r < size; r += 1) {
    for (let v = 0; v < size; v += 1) {
      let spot = -1;
      let count = 0;
      for (let c = 0; c < size; c += 1) {
        const idx = r * size + c;
        if (grid[idx] === v) {
          count = 2;
          break;
        }
        if (grid[idx] < 0 && getCandidates(grid, size, boxRows, boxCols, idx).includes(v)) {
          spot = idx;
          count += 1;
        }
      }
      if (count === 1 && spot >= 0) return { idx: spot, val: v };
    }
  }

  // 3. Bounded logical deduction from visible board
  const solved = cachedSolved ?? solveVisibleBoard(grid, size, boxRows, boxCols);
  if (solved) {
    for (let i = 0; i < grid.length; i += 1) {
      if (grid[i] < 0 && solved[i] >= 0) {
        return { idx: i, val: solved[i], solved };
      }
    }
  }

  // Fallback: minimum-remaining-values empty cell
  for (let i = 0; i < grid.length; i += 1) {
    if (grid[i] < 0) {
      const cands = getCandidates(grid, size, boxRows, boxCols, i);
      if (cands.length > 0) return { idx: i, val: cands[0] };
    }
  }
  return null;
}

async function runGemdokuTrial(
  page: Page,
  appUrl: string,
  difficultyId: string,
  seed: string,
  skill: SkillProfileName,
  options?: { maxMs?: number; captureMid?: (label: string) => Promise<void> },
): Promise<PlaytestTrialRecord> {
  const profile = SKILL_PROFILES[skill];
  const rng = createSeededRng(`${difficultyId}:${seed}:${skill}`);
  const maxMs = options?.maxMs ?? MAX_TRIAL_MS;
  const queryUrl = buildPlaytestConfigUrl(appUrl, {
    difficultyId,
    seed,
  });

  await page.goto(queryUrl, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => {
    const pt = (window as any).__cognotikPlaytest;
    const canvas = document.getElementById("board") as HTMLCanvasElement | null;
    if (!pt || !canvas) return false;
    const v = pt.getVisibleState();
    return canvas.width > 0 && canvas.height > 0 && v.grid.length === v.size * v.size;
  });
  await page.waitForTimeout(160);

  const watchdog = createStagnationWatchdog({
    maxStagnantMs: 5_000,
    maxTotalMs: maxMs,
  });

  let outcome: TrialOutcome = "timeout";
  let capturedMid = false;
  let cachedSolved: number[] | null = null;
  let mistakesMade = 0;

  while (true) {
    const snap = await page.evaluate(() => {
      const pt = (window as any).__cognotikPlaytest;
      if (!pt) return null;
      return {
        phase: pt.getPhase() as string,
        metrics: pt.getMetrics() as PlaytestLiveMetrics,
        visible: pt.getVisibleState() as GemdokuVisibleState,
      };
    });
    if (!snap) break;

    if (snap.phase === "won") {
      outcome = "won";
      break;
    }

    const fp = `${snap.metrics.moves}:${snap.metrics.progress.toFixed(3)}:${snap.visible.conflicts.length}`;
    const status = watchdog.tick(fp);
    if (status !== "ok") {
      outcome = status;
      break;
    }

    // Close popout if it accidentally blocks board clicks
    if (snap.visible.popoutOpen) {
      await page.keyboard.press("Escape");
      await page.waitForTimeout(30);
    }

    // If there is a player-placed conflict, erase it first
    const playerConflict = snap.visible.conflicts.find(
      (idx) => snap.visible.givens[idx] < 0 && snap.visible.grid[idx] >= 0,
    );
    if (playerConflict !== undefined) {
      const pos = snap.visible.cellPositions[playerConflict];
      if (pos && pos.x > 0 && pos.y > 0) {
        await page.mouse.click(pos.x, pos.y);
        await page.waitForTimeout(35);
        await page.keyboard.press("Backspace");
        await page.waitForTimeout(50);
      }
      continue;
    }

    const move = deduceNextMove(snap.visible, cachedSolved);
    if (!move) {
      outcome = "softlock";
      break;
    }
    if (move.solved) cachedSolved = move.solved;

    let placedVal = move.val;
    if (rng() < profile.mistakeRate * 0.5) {
      // Simulate occasional human misclick on an adjacent gem
      placedVal = (move.val + 1) % snap.visible.size;
      mistakesMade += 1;
    }

    const pos = snap.visible.cellPositions[move.idx];
    if (pos && pos.x > 0 && pos.y > 0) {
      await page.mouse.click(pos.x, pos.y);
      await page.waitForTimeout(30);
      // Place gem via keyboard digit (1..9)
      const key = placedVal < 9 ? String(placedVal + 1) : String.fromCharCode(65 + placedVal - 9);
      await page.keyboard.press(key);
      await page.waitForTimeout(55);
    }

    if (!capturedMid && options?.captureMid && watchdog.elapsedMs() >= Math.min(2_200, maxMs * 0.4)) {
      capturedMid = true;
      await options.captureMid(`${difficultyId} (${seed})`);
    }
  }

  const finalSnap = await page.evaluate(() => {
    const pt = (window as any).__cognotikPlaytest;
    return {
      cfg: pt.getConfig() as PlaytestConfigSnapshot,
      metrics: pt.getMetrics() as PlaytestLiveMetrics,
    };
  });

  return {
    gameId: "gemdoku",
    difficultyId,
    difficultyRank: getDifficultyMeta(difficultyId).rank,
    levelOrMode: finalSnap.cfg.levelOrMode ?? "9x9-classic",
    seed,
    skillProfile: skill,
    outcome,
    score: finalSnap.metrics.score,
    elapsedMs: Math.max(finalSnap.metrics.elapsedMs, watchdog.elapsedMs()),
    moves: finalSnap.metrics.moves ?? 0,
    progress: finalSnap.metrics.progress ?? 0,
    mistakes: Math.max(finalSnap.metrics.mistakes ?? 0, mistakesMade),
    configUrl: buildPlaytestConfigUrl("../../index.html", {
      difficultyId,
      seed,
    }),
    params: finalSnap.cfg.params,
    custom: finalSnap.metrics.custom,
    timestamp: new Date().toISOString(),
  };
}

test.describe("Gemdoku — Fair Playtest & Difficulty Calibration", () => {
  test("runs multi-seed difficulty benchmark and builds narrated HTML analysis report", async ({
    page,
  }) => {
    test.setTimeout(300_000);
    const server = await (harness.config.startServer
      ? harness.config.startServer()
      : startStaticServer({
          rootDir: harness.config.repoRoot,
          ...(harness.config.server ?? {}),
        }));

    const timeline = new DemoTimeline({
      slug: "playtest",
      title: "Gemdoku — Difficulty Playtest & Calibration",
    });
    const report = new DemoReport({
      demoDir: PLAYTEST_DIR,
      demoRoot: DEMO_ROOT,
      slug: "playtest",
      title: "Gemdoku — Difficulty Playtest & Calibration Report",
      projectName: "Gemdoku",
      tokensCssPath: harness.config.tokensCssPath,
      timeline,
    });
    const narrator = new DemoNarrator({
      demoDir: PLAYTEST_DIR,
      ...(harness.config.narrator ?? {}),
    });

    report.init();
    await installDemoCursor(page);
    await narrator.prerender(Object.values(NARRATION));
    narrator.start();

    const trials: PlaytestTrialRecord[] = [];

    try {
      await showIntroSplash(page, narrator, {
        badge: "Playtest Analysis",
        title: "Gemdoku",
        subtitle: "Fair Simulated Player · Empirical Difficulty Calibration",
        commands: ["playtest:bench", "playtest:report"],
      });

      report.startSection("Empirical Benchmark Sweep");
      report.logNarration(NARRATION.intro);

      const showcaseTiers = new Set(["grade-3", "grade-10", "insane"]);
      for (const tier of TIERS) {
        for (let i = 0; i < TRIALS_PER_TIER; i += 1) {
          const seed = `CAL${String(i + 1).padStart(2, "0")}`;
          const isShowcase = i === 0 && showcaseTiers.has(tier);
          const rec = await runGemdokuTrial(page, server.url, tier, seed, "average", {
            captureMid: isShowcase
              ? async (label) => {
                  await report.capture(
                    page,
                    `mid-${tier}`,
                    `Live fair-bot deduction at ${label}.`,
                  );
                }
              : undefined,
          });
          trials.push(rec);
        }
      }
      report.endSection("passed");

      report.startSection("Difficulty Contrast Showcase");
      for (const [tier, line] of [
        ["grade-3", NARRATION.grade3],
        ["grade-10", NARRATION.normal],
        ["insane", NARRATION.insane],
      ] as const) {
        report.logNarration(line);
        await narrator.speakDuring(page, line, async () => {
          await runGemdokuTrial(page, server.url, tier, "SHOW01", "average", {
            maxMs: narrator.enabled ? 6_500 : 2_500,
          });
        });
        await report.capture(
          page,
          `showcase-${tier}`,
          `End-of-clip state at ${getDifficultyMeta(tier).label}.`,
        );
      }
      report.endSection("passed");

      const summary = summarizePlaytestTrials(trials, {
        gameId: "gemdoku",
        gameTitle: "Gemdoku",
        archetype: "Puzzle & Math · 3D Sudoku Deduction",
        scoringMode: "completion-time",
        notes: [
          `Fair deductive solver (average profile: naked/hidden singles + bounded visible-grid search, zero solution peeking).`,
          `Tested ${TRIALS_PER_TIER} seeded puzzles across ${TIERS.length} difficulty tiers.`,
        ],
      });
      writePlaytestArtifacts(PLAYTEST_DIR, trials, summary);
      report.attachPlaytestSummary(summary);

      report.startSection("Calibration Summary");
      report.logNarration(NARRATION.outro);
      await narrator.say(page, NARRATION.outro);
      await showOutroSplash(page, narrator);
      report.endSection("passed");

      expect(trials.length).toBeGreaterThan(0);
    } finally {
      const video = page.video();
      await page.close().catch(() => {});
      const rawVideoPath = video ? await video.path().catch(() => undefined) : undefined;
      if (narrator.enabled && rawVideoPath) {
        const composed = narrator.composeVideo(rawVideoPath);
        if (composed) {
          report.setVideo(composed);
        }
      }
      report.write();
      await server.stop();
    }
  });
});
