// Stores market data and derives returns.

export class Stock {
  name: string;
  prices: number[] = [];
  returns: number[] = [];

  constructor(name: string, initialPrice: number) {
    this.name = name;
    this.prices.push(initialPrice);
  }

  // --- Price handling ---

  currentPrice(): number {
    return this.prices[this.prices.length - 1];
  }

  updatePrice(newPrice: number) {
    if (newPrice <= 0) return;
    const prevPrice = this.currentPrice();
    this.prices.push(newPrice);

    // compute log return
    if (prevPrice > 0) {
      const r = Math.log(newPrice / prevPrice);
      // Log returns ARE additive: 1. Aggregate returns across time by summing 2. Use linear models (much simpler math)
      // Log returns reflect reality: Losing money is worse than gaining the same percentage.
      // Time symmetry (reversibility): Log returns reflect the true net effect correctly.
      this.returns.push(r);
    }
  }

  // --- Data access helpers ---

  getPrices(): number[] {
    return this.prices;
  }

  getReturns(): number[] {
    return this.returns;
  }

  latestReturn(): number | null {
    if (this.returns.length === 0) return null;
    return this.returns[this.returns.length - 1];
  }

  getLastNReturns(n: number): number[] {
    if (this.returns.length < n) return this.returns;
    return this.returns.slice(-n);
  }

  hasEnoughData(minPoints: number): boolean {
    return this.returns.length >= minPoints;
  }
}
