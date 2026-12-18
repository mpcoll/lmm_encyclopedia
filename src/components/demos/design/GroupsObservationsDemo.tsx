import { useMemo, useState } from 'react';
import { Slider } from '../ui';
import CurvePlot, { type Curve } from './CurvePlot';
import { balancedInterceptREML, optimalPerGroup, varTwoLevel } from '../../../lib/lmm/designmath';
import { mulberry32, normal } from '../../../lib/lmm/random';

/**
 * More participants or more trials? The standard error of an average over participants,
 * SE = √((τ² + σ²/n)/S), with S participants and n trials each. Top: for a fixed number of participants, more trials
 * only approach the floor τ/√S. Bottom: for a fixed budget S × (c + n), where one participant costs as much as c
 * trials, the SE is lowest at n* = (σ/τ)√c. A button checks the formula by simulating experiments at the chosen
 * design and fitting y ~ 1 + (1 | subj) to each (closed-form REML, identical to lme4 for balanced data).
 */
const N_GRID = Array.from({ length: 120 }, (_, k) => 2 * Math.pow(250, k / 119)); // 2 … 500, log-spaced
const S_CONTEXT = [10, 20, 40, 80];
const NSIM = 1000;

interface Check {
  key: string;
  S: number;
  n: number;
  sd: number;
  meanSE: number;
  formula: number;
  zeroTau: number;
}

export default function GroupsObservationsDemo() {
  const [tau, setTau] = useState(40);
  const [sigma, setSigma] = useState(150);
  const [budget, setBudget] = useState(4000);
  const [cost, setCost] = useState(30);
  const [n, setN] = useState(10);
  const [check, setCheck] = useState<Check | null>(null);
  const [running, setRunning] = useState(false);

  const S = Math.max(2, Math.floor(budget / (cost + n)));
  const key = JSON.stringify({ tau, sigma, S, n });

  const res = useMemo(() => {
    const se = (nn: number, SS: number) => Math.sqrt(varTwoLevel(tau, sigma, nn, SS));
    const fixedS: Curve[] = S_CONTEXT.filter((SS) => SS !== S).map((SS) => ({
      x: N_GRID,
      y: N_GRID.map((nn) => se(nn, SS)),
      label: `${SS} participants`,
      color: 'var(--text-muted)',
      faint: true,
      width: 1.2,
    }));
    fixedS.push({ x: N_GRID, y: N_GRID.map((nn) => se(nn, S)), label: `${S} participants`, color: 'var(--accent)', width: 2.4 });
    const budgetCurve: Curve[] = [
      { x: N_GRID, y: N_GRID.map((nn) => se(nn, budget / (cost + nn))), label: 'fixed budget', color: 'var(--accent)', width: 2.4 },
    ];
    const nStar = Math.min(500, Math.max(2, optimalPerGroup(tau, sigma, cost)));
    const sStar = budget / (cost + nStar);
    return { fixedS, budgetCurve, nStar, sStar, seStar: se(nStar, sStar), seHere: se(n, S), floor: tau / Math.sqrt(S), seMax: se(2, 10) };
  }, [tau, sigma, budget, cost, n, S]);

  const runCheck = () => {
    setRunning(true);
    setTimeout(() => {
      const z = normal(mulberry32(2024));
      const y = new Float64Array(S * n);
      const est: number[] = [];
      let seSum = 0;
      let zero = 0;
      for (let r = 0; r < NSIM; r++) {
        for (let s = 0; s < S; s++) {
          const u = tau * z();
          for (let k = 0; k < n; k++) y[s * n + k] = 500 + u + sigma * z();
        }
        const f = balancedInterceptREML(y, S, n);
        est.push(f.estimate);
        seSum += f.se;
        if (f.tau === 0) zero++;
      }
      const m = est.reduce((a, b) => a + b, 0) / NSIM;
      const sd = Math.sqrt(est.reduce((a, b) => a + (b - m) ** 2, 0) / (NSIM - 1));
      setCheck({ key, S, n, sd, meanSE: seSum / NSIM, formula: Math.sqrt(varTwoLevel(tau, sigma, n, S)), zeroTau: zero / NSIM });
      setRunning(false);
    }, 20);
  };

  const yTop = Math.max(10, Math.ceil(Math.min(res.seMax, 120) / 10) * 10);
  return (
    <div>
      <p className="demo-panel-title">Fixed number of participants: more trials approach a floor</p>
      <CurvePlot
        ariaLabel="Standard error of the average against trials per participant, for several numbers of participants"
        curves={res.fixedS}
        xDomain={[2, 500]}
        logX
        yDomain={[0, yTop]}
        xLabel="Trials per participant (n, log scale)"
        yLabel="Standard error (ms)"
        hlines={[{ y: res.floor, label: `floor τ/√S = ${res.floor.toFixed(1)} ms for ${S} participants`, below: true }]}
        markers={[{ x: n, y: res.seHere }]}
        height={250}
        labelSpace={110}
      />
      <p className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Fixed budget of {budget} trial-equivalents: trade participants for trials
      </p>
      <CurvePlot
        ariaLabel="Standard error of the average against trials per participant when the total budget is fixed"
        curves={res.budgetCurve}
        xDomain={[2, 500]}
        logX
        yDomain={[0, yTop]}
        xLabel="Trials per participant (n, log scale); participants S = budget / (cost + n)"
        yLabel="Standard error (ms)"
        markers={[
          { x: res.nStar, y: res.seStar, color: 'var(--c-decide)', label: `best: n ≈ ${Math.round(res.nStar)}, S ≈ ${Math.floor(res.sStar)}` },
          { x: n, y: Math.sqrt(varTwoLevel(tau, sigma, n, budget / (cost + n))) },
        ]}
        height={250}
        labelSpace={110}
      />
      <div className="demo-readout">
        <span>
          Chosen design: <b>{S}</b> participants × <b>{n}</b> trials, SE = <b>{res.seHere.toFixed(2)}</b> ms
        </span>
        <span>
          Best for this budget: n* = (σ/τ)√c ≈ <b>{Math.round(res.nStar)}</b>, SE = <b>{res.seStar.toFixed(2)}</b> ms
        </span>
      </div>
      <div className="demo-controls">
        <Slider label="Between-participant SD (τ)" value={tau} min={5} max={100} step={5} unit="ms" onChange={setTau} />
        <Slider label="Trial-to-trial SD (σ)" value={sigma} min={20} max={300} step={10} unit="ms" onChange={setSigma} />
        <Slider label="Cost of a participant (c, in trials)" value={cost} min={0} max={200} step={5} onChange={setCost} />
        <Slider label="Budget (trial-equivalents)" value={budget} min={1000} max={10000} step={500} onChange={setBudget} />
        <Slider label="Trials per participant (n)" value={n} min={2} max={200} step={1} onChange={setN} />
      </div>
      <div className="spin-buttons" style={{ marginTop: '0.7rem', flexWrap: 'wrap' }}>
        <button type="button" className="demo-button arena-go" onClick={runCheck} disabled={running}>
          {running ? 'Simulating…' : `Check by simulation (${NSIM} experiments)`}
        </button>
      </div>
      {check && (
        <div className={check.key === key ? undefined : 'arena-results is-stale'}>
          <table className="demo-table">
            <thead>
              <tr>
                <th>{check.S} participants × {check.n} trials</th>
                <th>Standard error (ms)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Formula √((τ² + σ²/n)/S)</td>
                <td>{check.formula.toFixed(2)}</td>
              </tr>
              <tr>
                <td>SD of the {NSIM} simulated estimates</td>
                <td>{check.sd.toFixed(2)}</td>
              </tr>
              <tr>
                <td>Mean SE reported by the mixed model</td>
                <td>{check.meanSE.toFixed(2)}</td>
              </tr>
            </tbody>
          </table>
          <p className="demo-note">
            Monte Carlo uncertainty of the SD: about ±{((check.sd / Math.sqrt(2 * (NSIM - 1))) * 1.96).toFixed(2)} ms. The between-participant SD was estimated at 0
            (a singular fit) in {(100 * check.zeroTau).toFixed(0)}% of experiments.
            {check.key !== key && ' The settings changed since this check: run it again.'}
          </p>
        </div>
      )}
    </div>
  );
}
