// This module computes portfolio weights using different strategies.
// It combines:
// - Risk (from RiskModel)
// - Correlation (from CorrelationModel)
// - Optional return signal (momentum from prices)

import { Stock } from "./stock";
import { RiskModel } from "./riskModel";
import { CorrelationModel } from "./correlationModel";

export class Optimization {

  // --- 1. Inverse Volatility ---
  // w_i ∝ 1 / sigma_i
  static inverseVolatility(stocks: Stock[], riskModel: RiskModel): Map<Stock, number> {
    const weights = new Map<Stock, number>();
    let sum = 0;

    for (const s of stocks) {
      const vol = Math.sqrt(riskModel.getTotalRisk(s));
      const w = vol > 0 ? 1 / vol : 0;
      weights.set(s, w);
      sum += w;
    }

    // normalize
    for (const s of stocks) {
      weights.set(s, (weights.get(s)! / sum));
    }

    return weights;
  }


  // --- 2. Correlation-aware heuristic ---
  // Penalize stocks that are highly correlated with others
  static correlationAware(
    stocks: Stock[],
    riskModel: RiskModel,
    corrModel: CorrelationModel,
    corrPenalty: number = 1.0
  ): Map<Stock, number> {

    const weights = new Map<Stock, number>();
    let sum = 0;

    for (let i = 0; i < stocks.length; i++) {
      const s = stocks[i];

      const vol = Math.sqrt(riskModel.getTotalRisk(s));
      const avgCorr = corrModel.getAverageCorrelation(i);

      // penalize high correlation
      const penalty = 1 + corrPenalty * avgCorr;

      const w = vol > 0 ? (1 / vol) / penalty : 0;

      weights.set(s, w);
      sum += w;
    }

    // normalize
    for (const s of stocks) {
      weights.set(s, weights.get(s)! / sum);
    }

    return weights;
  }


  // --- 3. Risk Parity (iterative approximation) ---
  // Goal: equal risk contribution
  static riskParity(
    stocks: Stock[],
    riskModel: RiskModel,
    corrModel: CorrelationModel,
    iterations: number = 50,
    learningRate: number = 0.01
  ): Map<Stock, number> {

    const n = stocks.length;
    let weights = new Array(n).fill(1 / n); // start equal

    for (let iter = 0; iter < iterations; iter++) {

      const totalRisk = Optimization.portfolioVol(weights, stocks, riskModel, corrModel);

      for (let i = 0; i < n; i++) {
        const rc = Optimization.riskContribution(i, weights, stocks, riskModel, corrModel);

        // target = equal contribution
        const target = totalRisk / n;

        // adjust weight
        const diff = rc - target;
        weights[i] -= learningRate * diff;

        // keep weights positive
        if (weights[i] < 0) weights[i] = 1e-6;
      }

      // normalize weights
      const sum = weights.reduce((a, b) => a + b, 0);
      weights = weights.map(w => w / sum);
    }

    // convert to Map
    const result = new Map<Stock, number>();
    for (let i = 0; i < n; i++) {
      result.set(stocks[i], weights[i]);
    }

    return result;
  }


  // --- Momentum signal (expected return proxy) ---
  // short-term avg - long-term avg
  static momentum(stock: Stock, shortWindow: number = 10, longWindow: number = 50): number {

    const returns = stock.getReturns();

    if (returns.length < longWindow) return 0;

    const short = returns.slice(-shortWindow);
    const long = returns.slice(-longWindow);

    const avgShort = short.reduce((a, b) => a + b, 0) / short.length;
    const avgLong = long.reduce((a, b) => a + b, 0) / long.length;

    return avgShort - avgLong;
  }


  // --- Apply momentum tilt ---
  static applyMomentumTilt(
    baseWeights: Map<Stock, number>,
    k: number = 1.0
  ): Map<Stock, number> {

    const adjusted = new Map<Stock, number>();
    let sum = 0;

    for (const [stock, w] of baseWeights.entries()) {
      const signal = Optimization.momentum(stock);

      const newW = w * (1 + k * signal);

      adjusted.set(stock, newW);
      sum += newW;
    }

    // normalize
    for (const s of adjusted.keys()) {
      adjusted.set(s, adjusted.get(s)! / sum);
    }

    return adjusted;
  }


  // --- Helpers ---

  private static portfolioVol(
    weights: number[],
    stocks: Stock[],
    riskModel: RiskModel,
    corrModel: CorrelationModel
  ): number {

    let variance = 0;

    for (let i = 0; i < stocks.length; i++) {
      for (let j = 0; j < stocks.length; j++) {

        const var_i = riskModel.getTotalRisk(stocks[i]);
        const var_j = riskModel.getTotalRisk(stocks[j]);

        const rho = corrModel.getCorrelation(i, j);

        const cov = rho * Math.sqrt(var_i) * Math.sqrt(var_j);

        variance += weights[i] * weights[j] * cov;
      }
    }

    return Math.sqrt(variance);
  }


  private static riskContribution(
    i: number,
    weights: number[],
    stocks: Stock[],
    riskModel: RiskModel,
    corrModel: CorrelationModel
  ): number {

    let sum = 0;

    for (let j = 0; j < stocks.length; j++) {

      const var_i = riskModel.getTotalRisk(stocks[i]);
      const var_j = riskModel.getTotalRisk(stocks[j]);

      const rho = corrModel.getCorrelation(i, j);

      const cov = rho * Math.sqrt(var_i) * Math.sqrt(var_j);

      sum += weights[j] * cov;
    }

    return weights[i] * sum;
  }
}
