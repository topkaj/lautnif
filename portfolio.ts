import { Stock } from "./stock";
import { RiskModel } from "./riskModel";
import { CorrelationModel } from "./correlationModel";
import { Optimization } from "./optimization";

type RiskProfile = 'conservative' | 'balanced' | 'risky';


export class Portfolio {
  private positions: Map<Stock, number> = new Map(); // shares
  private budget: number;
  private riskProfile: RiskProfile;

  constructor(initialBudget: number, riskProfile: RiskProfile) {
    this.budget = initialBudget;
    this.riskProfile = riskProfile;
  }

  getProfile(): RiskProfile {
    return this.riskProfile;
  }

  // --- Position management ---

  setPosition(stock: Stock, shares: number) {
    this.positions.set(stock, shares);
  }

  getPosition(stock: Stock): number {
    return this.positions.get(stock) ?? 0;
  }

  getStocks(): Stock[] {
    return Array.from(this.positions.keys());
  }

  // --- Valuation ---

  totalValue(): number {
    let total = this.budget;

    for (const [stock, shares] of this.positions.entries()) {
      total += shares * stock.currentPrice();
    }

    return total;
  }

  weight(stock: Stock): number {
    const total = this.totalValue();
    if (total === 0) return 0;

    const value = this.getPosition(stock) * stock.currentPrice();
    return value / total;
  }

  weights(): Map<Stock, number> {
    const w = new Map<Stock, number>();
    const total = this.totalValue();

    for (const [stock, shares] of this.positions.entries()) {
      const value = shares * stock.currentPrice();
      w.set(stock, total > 0 ? value / total : 0);
    }

    return w;
  }

  // --- Portfolio risk ---

  // Compute portfolio variance: w^T Σ w
  portfolioVariance(riskModel: RiskModel, corrModel: CorrelationModel): number {
    const stocks = this.getStocks();
    const n = stocks.length;

    let variance = 0;

    for (let i = 0; i < n; i++) {
      const si = stocks[i];
      const wi = this.weight(si);
      const var_i = riskModel.getTotalRisk(si); // variance-like

      for (let j = 0; j < n; j++) {
        const sj = stocks[j];
        const wj = this.weight(sj);
        const var_j = riskModel.getTotalRisk(sj);

        const rho = corrModel.getCorrelation(i, j);
        // If ρ = 1 → move together → no diversification
        // If ρ = 0 → independent → diversification
        // If ρ < 0 → hedge → strong diversification

        // covariance = rho * sigma_i * sigma_j
        const cov_ij = rho * Math.sqrt(var_i) * Math.sqrt(var_j);

        variance += wi * wj * cov_ij;
      }
    }

    return variance;
  }

  portfolioVolatility(riskModel: RiskModel, corrModel: CorrelationModel): number {
    return Math.sqrt(this.portfolioVariance(riskModel, corrModel));
  }

  // --- Rebalancing (basic version) ---
  rebalanceEqualWeight() {
    const stocks = this.getStocks();
    const total = this.totalValue();

    if (stocks.length === 0) return;

    const targetWeight = 1 / stocks.length;

    for (const stock of stocks) {
      const targetValue = total * targetWeight;
      const currentShares = this.getPosition(stock);
      const currentValue = currentShares * stock.currentPrice();

      const diffValue = targetValue - currentValue;
      const sharesToTrade = diffValue / stock.currentPrice();

      this.positions.set(stock, currentShares + sharesToTrade);
    }
  }

  rebalance(
    riskModel: RiskModel,
    corrModel: CorrelationModel
  ) {
    const stocks = this.getStocks();
    if (stocks.length === 0) return;

    let weights: Map<Stock, number>;

    // --- Strategy selection based on risk profile ---
    switch (this.riskProfile) {

      case 'conservative':
        // Focus: minimize volatility
        weights = Optimization.inverseVolatility(stocks, riskModel);
        break;

      case 'balanced':
        // Focus: diversification + mild return signal
        weights = Optimization.correlationAware(
          stocks,
          riskModel,
          corrModel,
          1.0 // correlation penalty strength
        );

        // small momentum tilt
        weights = Optimization.applyMomentumTilt(weights, 0.5);
        break;

      case 'risky':
        // Focus: efficient risk usage + stronger trend following
        weights = Optimization.riskParity(
          stocks,
          riskModel,
          corrModel
        );

        // stronger momentum tilt
        weights = Optimization.applyMomentumTilt(weights, 1.0);
        break;

      default:
        throw new Error(`No risk profile supported: ${this.riskProfile}`)
    }

    // --- Convert weights → positions ---
    const total = this.totalValue();

    for (const stock of stocks) {
      const targetWeight = weights.get(stock) ?? 0;
      const targetValue = total * targetWeight;

      const price = stock.currentPrice();
      if (price <= 0) continue;

      const targetShares = targetValue / price;

      // 👉 This assumes: no transaction costs, no constraints
      // NICE TO HAVE: min/max position sizes, turnover limits, trading costs
      this.positions.set(stock, targetShares);
    }
  }
}
