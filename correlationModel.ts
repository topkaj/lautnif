// This module estimates a DYNAMIC correlation matrix between stocks.
// It uses an EWMA (Exponentially Weighted Moving Average) of COVARIANCE.
//

// GOAL: It learns how stocks returns move together over time

// Key ideas:
// 1) We work with RETURNS (from stock.ts), not prices.
// 2) We estimate covariance first, then normalize to get correlation.
// 3) We update everything ONLINE (day by day), no pre-known parameters per stock.
//
// Math (discrete-time EWMA):
//   Cov_ij(t) = lambda * Cov_ij(t-1) + (1 - lambda) * r_i(t) * r_j(t)
//
// Then correlation:
//   rho_ij(t) = Cov_ij(t) / (sigma_i(t) * sigma_j(t))
//
// Where sigma_i comes from the RiskModel (vol + shock) for stock i.

import { Stock } from "./stock";
import { RiskModel } from "./riskModel";

export type CorrelationConfig = {
  lambda: number;          // decay factor for EWMA (e.g., 0.94)
  minVariance?: number;    // small floor to avoid division by zero
  crisisBoost?: number;    // optional multiplier during spikes (>1.0), e.g., 1.1-1.3
  crisisThresholdK?: number; // threshold multiplier to detect spikes (uses per-stock vol)
};

// Internal storage type for covariance matrix entries
// We store a full matrix keyed by (iIndex, jIndex) for speed and simplicity.
type CovKey = string; // "i|j"

function key(i: number, j: number): CovKey {
  return `${i}|${j}`;
}

export class CorrelationModel {
  private stocks: Stock[];
  private riskModel: RiskModel;
  private config: Required<CorrelationConfig>;

  // Covariance matrix (EWMA-updated)
  private cov: Map<CovKey, number> = new Map();

  constructor(stocks: Stock[], riskModel: RiskModel, config: CorrelationConfig) {
    this.stocks = stocks;
    this.riskModel = riskModel;

    // defaults for optional params
    this.config = {
      lambda: config.lambda,
      minVariance: config.minVariance ?? 1e-8,
      crisisBoost: config.crisisBoost ?? 1.0, // 1.0 = no boost
      crisisThresholdK: config.crisisThresholdK ?? 3,
    };

    // Initialize covariance matrix with zeros
    // NOTE: At t=0 we know nothing, so start at 0 and learn over time
    for (let i = 0; i < this.stocks.length; i++) {
      for (let j = 0; j < this.stocks.length; j++) {
        this.cov.set(key(i, j), 0);
      }
    }
  }

  // --- Core update ---
  // Call this once per day AFTER stocks have new returns and riskModel updated.
  update() {
    const lambda = this.config.lambda;

    // Collect latest returns for all stocks
    const latestReturns: (number | null)[] = this.stocks.map(s => s.latestReturn());

    // Update each pair (i, j)
    for (let i = 0; i < this.stocks.length; i++) {
      const r_i = latestReturns[i];
      if (r_i === null) continue; // skip if not enough data

      for (let j = 0; j < this.stocks.length; j++) {
        const r_j = latestReturns[j];
        if (r_j === null) continue;

        const k = key(i, j);
        const prev = this.cov.get(k) ?? 0;

        // --- Optional crisis behavior ---
        // If either stock has a spike relative to its current volatility,
        // we slightly amplify covariance updates (correlations tend to rise in crises).
        // EXAMPLE: Normal times - Tech vs Energy → low correlation / Crash - Everything falls together → correlation → 1
        let boost = 1.0;
        if (this.config.crisisBoost > 1.0) {
          const vol_i = Math.sqrt(Math.max(this.riskModel.getVol(this.stocks[i]), this.config.minVariance));
          const vol_j = Math.sqrt(Math.max(this.riskModel.getVol(this.stocks[j]), this.config.minVariance));

          const thr_i = this.config.crisisThresholdK * vol_i;
          const thr_j = this.config.crisisThresholdK * vol_j;

          if (Math.abs(r_i) > thr_i || Math.abs(r_j) > thr_j) {
            boost = this.config.crisisBoost; // e.g., 1.1–1.3
          }
        }

        // --- EWMA covariance update ---
        // Intuition:
        // - prev term keeps memory of past co-movements
        // - (r_i * r_j) is today's co-movement
        // - (1 - lambda) controls how much we learn from today
        const updated =
          lambda * prev + (1 - lambda) * boost * (r_i * r_j);

        this.cov.set(k, updated);
      }
    }
  }

  // --- Accessors ---

  // Raw covariance between stock i and j (by index)
  getCovariance(i: number, j: number): number {
    return this.cov.get(key(i, j)) ?? 0;
  }

  // Correlation between two stocks (normalized covariance)
  getCorrelation(i: number, j: number): number {
    const cov_ij = this.getCovariance(i, j);

    // Get vol (variance proxy) from RiskModel
    // NOTE: riskModel.getVol returns variance-like quantity (since we used r^2 updates)
    const var_i = Math.max(this.riskModel.getVol(this.stocks[i]), this.config.minVariance);
    const var_j = Math.max(this.riskModel.getVol(this.stocks[j]), this.config.minVariance);

    const sigma_i = Math.sqrt(var_i);
    const sigma_j = Math.sqrt(var_j);

    if (sigma_i === 0 || sigma_j === 0) return 0;

    const rho = cov_ij / (sigma_i * sigma_j);

    // Numerical safety: clip to [-1, 1]
    if (rho > 1) return 1;
    if (rho < -1) return -1;

    return rho;
  }

  // Full correlation matrix (NxN)
  getCorrelationMatrix(): number[][] {
    const n = this.stocks.length;
    const matrix: number[][] = [];

    for (let i = 0; i < n; i++) {
      const row: number[] = [];
      for (let j = 0; j < n; j++) {
        row.push(this.getCorrelation(i, j));
      }
      matrix.push(row);
    }

    return matrix;
  }

  // Optional helper: average correlation of a stock with all others
  // Useful later for diversification logic in portfolio
  // 👉 high avg corr → bad diversification / low avg corr → good diversification
  getAverageCorrelation(i: number): number {
    const n = this.stocks.length;
    if (n <= 1) return 0;

    let sum = 0;
    let count = 0;

    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      sum += this.getCorrelation(i, j);
      count++;
    }

    return count > 0 ? sum / count : 0;
  }
}
