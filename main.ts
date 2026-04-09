// main.ts

import { Stock } from "./stock";
import { RiskModel } from "./riskModel";
import { CorrelationModel } from "./correlationModel";
import { Portfolio } from "./portfolio";

// --- CONFIG ---

const NUM_STOCKS = 50;
const DAYS = 356;

// For comparison among strategies. But on implementation, DEPEND on the risk profile
const REBALANCE_FREQUENCY = 7; 

// --- Create stocks with initial prices ---

const stocks: Stock[] = [];

for (let i = 0; i < NUM_STOCKS; i++) {
  const initialPrice = 50 + Math.random() * 100;
  stocks.push(new Stock(`Stock_${i}`, initialPrice));
}

function isSystemReady(stocks: Stock[]): boolean {
  return stocks.every(s => s.getReturns().length >= 30);
}

// --- Create models ---

const riskModel = new RiskModel({
  lambda: 0.94,
  k: 3,
  alpha: 2,
  shockDecay: 0.9,
});

const corrModel = new CorrelationModel(stocks, riskModel, {
  lambda: 0.94,
  crisisBoost: 1.2,
});

// --- Create portfolio ---

const conservativePortfolio = new Portfolio(1000, 'conservative');
const balancedPortfolio = new Portfolio(1000, 'balanced');
const riskyPortfolio = new Portfolio(1000, 'risky');
const portfolios = [conservativePortfolio, balancedPortfolio, riskyPortfolio];

// initialize equal positions
const initialWeight = 1 / stocks.length;

for (const stock of stocks) {
  const price = stock.currentPrice();
  for (const portfolio of portfolios) {
      const shares = (portfolio.totalValue() * initialWeight) / price;
      portfolio.setPosition(stock, shares);
  }
}

// Simple normal generator (Box-Muller)
function randomNormal(mean: number, std: number): number {
  const u1 = Math.random();
  const u2 = Math.random();
  const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return z0 * std + mean;
}

// --- Simulation loop ---

for (let day = 1; day <= DAYS; day++) {

    // --- 1. Market-wide factor ---
  const isCrash = Math.random() < 0.01; // 1% chance
  const isSpike = Math.random() < 0.03; // 3% chance

  let marketShock = randomNormal(0, 0.005);

  if (isCrash) {
    marketShock = randomNormal(-0.08, 0.03);
  } else if (isSpike) {
    marketShock = randomNormal(0, 0.04);
  }

  // --- 2. Update each stock price ---
  for (const stock of stocks) {

    const prevPrice = stock.currentPrice();

    // idiosyncratic noise
    let idio = randomNormal(0, 0.01);

    // amplify correlation during crashes
    let totalShock = marketShock + idio;

    if (isCrash) {
      totalShock *= 1.5;
    }

    const newPrice = prevPrice * Math.exp(totalShock);

    stock.updatePrice(newPrice);
  }

  // 3. Update risk model
  riskModel.updateAll(stocks);

  // 4. Update correlation model
  corrModel.update();

  // 5. Rebalance periodically
  if (isSystemReady(stocks) && day % REBALANCE_FREQUENCY === 0) {
    for (const portfolio of portfolios) {
      portfolio.rebalance(riskModel, corrModel);
    }
  }

  // --- Logging ---
  if (day % 20 === 0) {
    console.log(`Day ${day}`);
    for (const portfolio of portfolios) {
      const value = portfolio.totalValue();
      const vol = portfolio.portfolioVolatility(riskModel, corrModel);
      const profile = portfolio.getProfile();
      console.log(`[${profile}] Portfolio Value: ${value.toFixed(2)}`);
      console.log(`[${profile}] Portfolio Volatility: ${vol.toFixed(4)}`);
    }
    console.log('---------------------------');
  }
}

for (const portfolio of portfolios) {
  const value = portfolio.totalValue();
  const profile = portfolio.getProfile();
  console.log(`[${profile}] Final Portfolio Value: ${value.toFixed(2)}`);
}

/*
🚀 Next upgrades
Multiple market factors (sectors)
Volatility regimes (calm vs turbulent)
Liquidity shocks (random freezes)
Mean-reversion vs trend regimes
*/