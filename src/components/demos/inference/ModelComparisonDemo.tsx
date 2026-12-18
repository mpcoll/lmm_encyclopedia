import { useMemo, useState } from 'react';
import { Slider, Segmented } from '../ui';
import { lmer, type LmerFit } from '../../../lib/lmm/fit';
import { pChisqUpper } from '../../../lib/lmm/distributions';
import { mulberry32, normal } from '../../../lib/lmm/random';
import type { Data } from '../../../lib/lmm/design';

/**
 * Four nested candidate models fitted to one simulated dataset, compared by log-likelihood, AIC, BIC and
 * likelihood-ratio tests, by ML or by REML. Changing the unit of the participant-level covariate age (years, months or
 * days) leaves the ML likelihoods unchanged but shifts the REML likelihood of the model that contains age by log(12) or
 * log(365), which is why REML fits cannot be used to compare fixed effects.
 */
const N_SUBJ = 20;
const PER = 10;

function simulate(effect: number, slopeSD: number, seed: number): Data {
  const z = normal(mulberry32(Math.imul(seed + 5, 0x9e3779b1) >>> 0));
  const y: number[] = [];
  const x: number[] = [];
  const age: number[] = [];
  const subj: string[] = [];
  for (let s = 0; s < N_SUBJ; s++) {
    const u0 = 50 * z();
    const u1 = slopeSD * z();
    const a = 20 + Math.floor(40 * ((s * 7) % N_SUBJ) / N_SUBJ) + 0.5; // ages 20 to 60 years, no true effect
    for (let k = 0; k < PER; k++) {
      const xv = 0.2 + (0.6 * k) / (PER - 1) + 0.02 * z(); // stimulus duration in seconds, 0.2 to 0.8
      y.push(500 + u0 + (effect + u1) * (xv - 0.5) + 80 * z());
      x.push(xv);
      age.push(a);
      subj.push(`s${s + 1}`);
    }
  }
  return { y, x, age, subj };
}

const MODELS = [
  { id: 'M1', formula: 'y ~ 1 + (1 | subj)', changes: '' },
  { id: 'M2', formula: 'y ~ x + (1 | subj)', changes: 'fixed' },
  { id: 'M3', formula: 'y ~ x + (1 + x | subj)', changes: 'random' },
  { id: 'M4', formula: 'y ~ x + age + (1 + x | subj)', changes: 'fixed' },
];

export default function ModelComparisonDemo() {
  const [crit, setCrit] = useState<'ML' | 'REML'>('ML');
  const [unit, setUnit] = useState<'years' | 'months' | 'days'>('years');
  const [effect, setEffect] = useState(100);
  const [slopeSD, setSlopeSD] = useState(100);
  const [seed, setSeed] = useState(1);

  const data = useMemo(() => simulate(effect, slopeSD, seed), [effect, slopeSD, seed]);
  const fits = useMemo(() => {
    const scale = unit === 'days' ? 365 : unit === 'months' ? 12 : 1;
    const d: Data = { ...data, age: (data.age as number[]).map((v) => v * scale) };
    return MODELS.map((mod) => lmer(mod.formula, d, { REML: crit === 'REML' }));
  }, [data, unit, crit]);

  const minAIC = Math.min(...fits.map((f) => f.AIC));
  const minBIC = Math.min(...fits.map((f) => f.BIC));
  const lrtCell = (i: number) => {
    if (i === 0) return '';
    const a: LmerFit = fits[i - 1];
    const b: LmerFit = fits[i];
    const chisq = Math.max(0, a.objective - b.objective);
    const df = b.npar - a.npar;
    const invalid = crit === 'REML' && MODELS[i].changes === 'fixed';
    const text = `χ²(${df}) = ${chisq.toFixed(2)}, p = ${pChisqUpper(chisq, df) < 0.001 ? '< .001' : pChisqUpper(chisq, df).toFixed(3)}`;
    return invalid ? `${text} — not valid: REML fits with different fixed effects` : text;
  };

  return (
    <div>
      <div className="demo-controls">
        <Slider label="True effect of x" value={effect} min={0} max={200} step={10} unit=" ms per s" onChange={setEffect} />
        <Slider label="SD of the effect across participants" value={slopeSD} min={0} max={200} step={10} unit=" ms per s" onChange={setSlopeSD} />
      </div>
      <div className="demo-row">
        <Segmented
          label="Fitted by"
          options={[
            { value: 'ML', label: 'ML' },
            { value: 'REML', label: 'REML' },
          ]}
          value={crit}
          onChange={setCrit}
        />
        <Segmented
          label="Unit of age"
          options={[
            { value: 'years', label: 'years' },
            { value: 'months', label: 'months' },
            { value: 'days', label: 'days' },
          ]}
          value={unit}
          onChange={setUnit}
        />
        <div className="spin-buttons" style={{ alignSelf: 'flex-end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
            New sample
          </button>
        </div>
      </div>
      <div className="arena-table-wrap">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Parameters</th>
              <th>log-likelihood</th>
              <th>AIC</th>
              <th>ΔAIC</th>
              <th>BIC</th>
              <th>ΔBIC</th>
              <th>LRT against the row above</th>
            </tr>
          </thead>
          <tbody>
            {fits.map((f, i) => (
              <tr key={MODELS[i].id}>
                <td>
                  <code>{MODELS[i].formula}</code>
                </td>
                <td>{f.npar}</td>
                <td>{f.logLik.toFixed(2)}</td>
                <td>{f.AIC.toFixed(1)}</td>
                <td style={{ fontWeight: f.AIC - minAIC < 1e-9 ? 700 : 400 }}>{(f.AIC - minAIC).toFixed(1)}</td>
                <td>{f.BIC.toFixed(1)}</td>
                <td style={{ fontWeight: f.BIC - minBIC < 1e-9 ? 700 : 400 }}>{(f.BIC - minBIC).toFixed(1)}</td>
                <td style={{ color: crit === 'REML' && MODELS[i].changes === 'fixed' ? 'var(--c-pitfall)' : undefined }}>{lrtCell(i)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Bold: the smallest AIC or BIC. The LRT between M2 and M3 adds a slope variance and a covariance; its χ²(2) p-value is conservative because
        the variance is tested at its boundary (see testing random effects).
      </p>
    </div>
  );
}
