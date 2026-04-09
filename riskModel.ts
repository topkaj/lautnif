import { Stock } from "./stock";

export type RiskConfig = {
  lambda: number;        // EWMA decay
  k: number;             // spike threshold
  alpha: number;         // downside penalty
  shockDecay: number;    // shock persistence
};

type RiskState = {
  vol: number;
  shock: number;
};

export class RiskModel {
  private config: RiskConfig;
  private state: Map<Stock, RiskState> = new Map();

  constructor(config: RiskConfig) {
    this.config = config;
  }

  private getState(stock: Stock): RiskState {
    if (!this.state.has(stock)) {
      this.state.set(stock, { vol: 1e-4, shock: 0 }); // todo: warm-up period
    }
    return this.state.get(stock)!;
  }

  // 👉 Losses increase risk more than gains
  private asymmetricR2(r: number): number {
    return r < 0 ? this.config.alpha * r * r : r * r;
  }

  update(stock: Stock) {
    const r = stock.latestReturn();
    if (r === null) return;

    const s = this.getState(stock);

    const r2 = this.asymmetricR2(r);
    const threshold = this.config.k * Math.sqrt(s.vol);

    // Spike detection: 👉 “Is this move unusual?”
    if (Math.abs(r) <= threshold) {
      // normal regime:

      // 1. update EWMA volatility
      s.vol =
        this.config.lambda * s.vol +
        (1 - this.config.lambda) * r2;
      // 2. decay shock
      s.shock = this.config.shockDecay * s.shock;
  
    } else {
      // spike decomposition
      const sign = r >= 0 ? 1 : -1;
      const normalR = sign * threshold;
      const shockR = r - normalR;

      // 1. normal part → volatility
      s.vol =
        this.config.lambda * s.vol +
        (1 - this.config.lambda) * this.asymmetricR2(normalR);

      // 2. excess part → shock memory
      s.shock =
        this.config.shockDecay * s.shock +
        (1 - this.config.shockDecay) * (shockR * shockR);
    }
  }

  updateAll(stocks: Stock[]) {
    for (const s of stocks) {
      this.update(s);
    }
  }

  getVol(stock: Stock): number {
    return this.getState(stock).vol;
  }

  getShock(stock: Stock): number {
    return this.getState(stock).shock;
  }

  private rollingVariance(stock: Stock, window: number = 30): number {
    const returns = stock.getReturns();

    if (returns.length < window) return 0;

    const slice = returns.slice(-window);

    const mean = slice.reduce((a, b) => a + b, 0) / slice.length;

    const variance =
      slice.reduce((sum, r) => sum + Math.pow(r - mean, 2), 0) / slice.length;

    return variance;
  }

  // 👉 Distinguish: normal market noise + exceptional events
  getTotalRisk(stock: Stock): number {
    const state = this.getState(stock);

    const ewmaVar = state.vol; // reacts fast, captures recent volatility
    const rollingVar = this.rollingVariance(stock, 30); // stabilizes estimate, anchors to history
    const shock = state.shock; // captures spikes, decays over time

    return  0.7 * ewmaVar + 0.3 * rollingVar + shock; 
  }
}
