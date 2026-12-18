import { useMemo, useState } from 'react';
import { Slider, Segmented, LinePlot, linearScale, niceTicks } from '../ui';
import { buildDesign } from '../../../lib/lmm/design';
import { LmerModel } from '../../../lib/lmm/fit';
import { groupLayout, simulateGroups, type GroupSpec } from './simgroups';

/**
 * The profiled deviance of a random-intercept model, y ~ 1 + (1 | g), as a function of its single covariance
 * parameter θ = τ/σ. For each θ on a grid, the penalized least-squares step gives β̂(θ), the conditional modes and
 * the penalized residual sum of squares; the criterion is the sum of a fit term and a complexity term. The reader
 * picks a θ and sees what the PLS step gives there, and where the optimizer's minimum lies.
 */
const SIGMA = 100;
const THETA_MAX = 2;

export default function ProfiledDevianceDemo() {
  const [groups, setGroups] = useState(8);
  const [perGroup, setPerGroup] = useState(6);
  const [tau, setTau] = useState(40);
  const [seed, setSeed] = useState(5);
  const [crit, setCrit] = useState<'REML' | 'ML'>('REML');
  const [theta, setTheta] = useState(0.6);

  const res = useMemo(() => {
    const spec: GroupSpec = { groups, perGroup, tau, sigma: SIGMA, beta0: 500 };
    const data = groupLayout(spec);
    const { y } = simulateGroups(spec, seed);
    data.y = Array.from(y);
    const design = buildDesign('y ~ 1 + (1 | g)', data);
    const model = LmerModel.fromDesign(design, crit === 'REML');
    const fit = model.fit('y ~ 1 + (1 | g)');
    const grid = Array.from({ length: 161 }, (_, i) => (THETA_MAX * i) / 160);
    const n = design.n;
    const nmp = crit === 'REML' ? n - 1 : n;
    const at0 = model.evaluate([0])!;
    const fitTerm = (s: { pwrss: number }) => nmp * (1 + Math.log((2 * Math.PI * s.pwrss) / nmp));
    const total: number[] = [];
    const logdet: number[] = [];
    const resid: number[] = [];
    const rx: number[] = [];
    for (const t of grid) {
      const s = model.evaluate([t])!;
      total.push(s.objective - at0.objective);
      logdet.push(s.ldL2 - at0.ldL2);
      resid.push(fitTerm(s) - fitTerm(at0));
      rx.push(s.ldRX2 - at0.ldRX2);
    }
    const groupMeans = Array.from({ length: groups }, (_, j) => {
      let sum = 0;
      for (let i = 0; i < perGroup; i++) sum += y[j * perGroup + i];
      return sum / perGroup;
    });
    return { model, fit, grid, total, logdet, resid, rx, at0, groupMeans, fitTerm };
  }, [groups, perGroup, tau, seed, crit]);

  const s = res.model.evaluate([theta])!;
    const conditional = Array.from({ length: groups }, (_, j) => s.beta[0] + s.b[j]);
  const thetaHat = res.fit.theta[0];
  const curveAt = (t: number) => res.model.evaluate([t])!.objective - res.at0.objective;
  const yLo = Math.min(...res.total, ...res.resid, -5);
  const yHi = Math.max(...res.logdet, ...res.total, 5);

  // Right panel: group means (no pooling) and conditional modes at the chosen θ.
  const W = 400;
  const H = 300;
  const m = { top: 24, right: 20, bottom: 34, left: 52 };
  const allV = [...res.groupMeans, ...conditional];
  const lo = Math.min(...allV) - 5;
  const hi = Math.max(...allV) + 5;
  const sy = linearScale([lo, hi], [H - m.bottom, m.top]);
  const xL = m.left + 50;
  const xR = W - m.right - 60;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of groups" value={groups} min={3} max={30} step={1} onChange={setGroups} />
        <Slider label="Observations per group" value={perGroup} min={2} max={30} step={1} onChange={setPerGroup} />
        <Slider label="True between-group SD τ" value={tau} min={0} max={100} step={5} onChange={setTau} />
      </div>
      <div className="demo-row">
        <Segmented
          label="Criterion"
          options={[
            { value: 'REML', label: 'REML criterion' },
            { value: 'ML', label: 'ML deviance' },
          ]}
          value={crit}
          onChange={setCrit}
        />
        <div className="spin-buttons" style={{ alignSelf: 'flex-end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
            New dataset
          </button>
        </div>
      </div>
      <div className="demo-pair">
        <div>
          <p className="demo-panel-title">The criterion as a function of θ (change from θ = 0)</p>
          <LinePlot
            x={res.grid}
            width={420}
            height={300}
            series={[
              { y: res.total, label: 'total', color: 'var(--text)' },
              { y: res.logdet, label: 'log|L|²', color: 'var(--c-decide)', dashed: true },
              { y: res.resid, label: 'fit', color: 'var(--accent)', dashed: true },
              ...(crit === 'REML' ? [{ y: res.rx, label: 'log|RX|²', color: 'var(--c-math)', dashed: true }] : []),
            ]}
            yDomain={[yLo, yHi]}
            xLabel="θ = τ / σ (relative between-group SD)"
            yLabel="Change in criterion"
            vlines={[{ x: theta, label: 'chosen θ', color: 'var(--text-muted)' }]}
            dots={[
              { x: thetaHat, y: curveAt(thetaHat), color: 'var(--c-pitfall)', r: 5 },
              { x: theta, y: curveAt(theta), color: 'var(--text)', r: 3.5 },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text)' }}>total criterion</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>log|L|² (complexity)</span>
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>residual term (fit)</span>
            {crit === 'REML' && <span style={{ ['--sw' as string]: 'var(--c-math)' }}>log|RX|² (REML term)</span>}
            <span>large dot: minimum found by the optimizer; small dot: chosen θ</span>
          </div>
        </div>
        <div>
          <p className="demo-panel-title">What penalized least squares gives at the chosen θ</p>
          <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Group means and conditional modes at the chosen theta">
            {niceTicks(lo, hi, 5).map((v) => (
              <g key={v}>
                <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
                <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
                  {v}
                </text>
              </g>
            ))}
            <text x={xL} y={H - 12} className="label" textAnchor="middle">
              Group means
            </text>
            <text x={xR} y={H - 12} className="label" textAnchor="middle">
              Fitted at chosen θ
            </text>
            {res.groupMeans.map((gm, j) => (
              <g key={j}>
                <line x1={xL} x2={xR} y1={sy(gm)} y2={sy(conditional[j])} stroke="var(--text-muted)" strokeWidth={1} opacity={0.7} />
                <circle cx={xL} cy={sy(gm)} r={3} fill="var(--text-muted)" />
                <circle cx={xR} cy={sy(conditional[j])} r={3} fill="var(--accent)" />
              </g>
            ))}
            <line x1={xR - 20} x2={xR + 20} y1={sy(s.beta[0])} y2={sy(s.beta[0])} stroke="var(--text)" strokeWidth={2} />
            <text x={xR + 24} y={sy(s.beta[0]) + 4} className="tick" style={{ fill: 'var(--text)' }}>
              intercept
            </text>
          </svg>
        </div>
      </div>
      <Slider label="Chosen θ" value={theta} min={0} max={THETA_MAX} step={0.02} format={(v) => v.toFixed(2)} onChange={setTheta} />
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th></th>
              <th>θ</th>
              <th>Intercept</th>
              <th>Residual SD</th>
              <th>τ = θ × SD</th>
              <th>Penalized RSS</th>
              <th>log|L|²</th>
              {crit === 'REML' && <th>log|RX|²</th>}
              <th>Criterion</th>
            </tr>
          </thead>
          <tbody>
            {[
              { label: 'Chosen θ', th: theta, st: s },
              { label: 'Optimum', th: thetaHat, st: res.model.evaluate([thetaHat])! },
            ].map((r) => (
              <tr key={r.label}>
                <td>{r.label}</td>
                <td>{r.th.toFixed(3)}</td>
                <td>{r.st.beta[0].toFixed(1)}</td>
                <td>{res.model.sigmaOf(r.st).toFixed(1)}</td>
                <td>{(r.th * res.model.sigmaOf(r.st)).toFixed(1)}</td>
                <td>{Math.round(r.st.pwrss)}</td>
                <td>{r.st.ldL2.toFixed(2)}</td>
                {crit === 'REML' && <td>{r.st.ldRX2.toFixed(2)}</td>}
                <td>{r.st.objective.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Truth: τ = {tau}, σ = {SIGMA}.{' '}
        {res.fit.singular ? 'The minimum is at θ = 0: a singular fit, with the between-group SD estimated at exactly 0.' : `Estimated: τ = ${res.fit.varcorr[0].sd[0].toFixed(1)}, σ = ${res.fit.sigma.toFixed(1)}.`}
      </p>
    </div>
  );
}
