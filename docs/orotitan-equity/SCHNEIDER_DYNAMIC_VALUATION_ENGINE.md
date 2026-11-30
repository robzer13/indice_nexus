# Schneider Dynamic Valuation Engine

The operational valuation page runs a local, non-certified reconstruction from a user-selected operational JSON. The uploaded file remains in the browser; this engine makes no Registry, Supabase, or server write. Its output is not represented as the original V09 model or as a financial certification.

## Core projection

The historical replay formula family is implemented as:

- Segment revenue compounds separately from the FY2026 EM and IA anchors using each year's growth assumption.
- EBIT is total revenue multiplied by the IFRS EBIT margin.
- NOPAT is EBIT after the effective tax rate.
- Explicit reinvestment is the change in revenue divided by incremental sales-to-capital.
- Core FCFF is NOPAT less explicit reinvestment.
- Terminal NOPAT grows by the core terminal-growth assumption; terminal reinvestment is terminal NOPAT times that growth divided by terminal ROIIC.
- Core terminal value is terminal FCFF divided by core WACC less core terminal growth.

Growth, margin, tax, and sales-to-capital reset values are reconstructed from the imported forecast rows and FY2026 anchors. Terminal growth and ROIIC reset values come from the supplied historical replay assumptions. WACC, stub FCFF, debt, and share-count proxies come from the imported JSON.

## PTC and shareholder returns

PTC annual FCFF remains imported from the operational JSON. This implementation does not recreate the upstream PTC forecasts or their synergy/integration logic. The validated P1.2 bridge discounts imported PTC FCFF and its terminal cashflow, then subtracts the discounted acquisition EV. The user can edit PTC WACC, PTC terminal growth, and acquisition EV. The PTC close date is read from the imported model and locked in the interface. Other acquisition, financing, ownership, and dilution rules remain fixed to the independently reconciled bridge.

The independent P1.2 reconstruction numerically validates the ACT/365 timing, stub, net-debt bridge, exit price, XIRR, and entry-price discount conventions against the supplied operational model. These are reconstruction conventions validated by the P1.2 controls, not claims that each convention appears in the original V09 implementation.

The simulated purchase price changes only the initial shareholder cashflow used for XIRR. The original valuation date is retained, so the hypothetical historical price is not an investment assumed to have occurred today. Intrinsic value is calculated separately from purchase price.

## Input and authority limits

Core WACC must be strictly greater than core terminal growth; PTC WACC must be strictly greater than PTC terminal growth. Decimal inputs accept comma or period as the decimal mark and reject incomplete or ambiguous values. XIRR accepts one initial investment followed only by positive dated shareholder flows, which guarantees a unique root; dates must be strictly increasing. Invalid or non-convergent inputs suppress calculated results. Reset restores the locally imported historical assumptions. The page remains analyst-only and cannot create a valuation lock, score, publication permission, or Registry valuation.
