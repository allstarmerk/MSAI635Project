// The quote window uses the mid-price available when each order was posted.
// Inventory and PnL are measured after the step, including the final liquidation charge.
(() => {
  "use strict";

  const colors = {
    bid: "#007767", ask: "#b74c2d", mid: "#697987", history: "#344f83",
    grid: "#e1e6e8", zero: "#adbcc5", label: "#53636b",
  };

  function tickSpacing(span, intervals) {
    const target = span / intervals;
    const unit = 10 ** Math.floor(Math.log10(target));
    return [1, 2, 2.5, 5, 10].find(f => f * unit >= target) * unit;
  }

  function valueRange(values, minimumPad) {
    const low = Math.min(...values);
    const high = Math.max(...values);
    const pad = Math.max(minimumPad, (high - low) * 0.08);
    return [low - pad, high + pad];
  }

  function formatValue(value, digits) {
    const rounded = Number(value.toFixed(digits));
    return (Object.is(rounded, -0) ? 0 : rounded).toFixed(digits);
  }

  function axes(canvas, timeRange, bounds, digits, fixedTicks) {
    const box = canvas.getBoundingClientRect();
    const width = box.width, height = box.height;
    if (width < 85 || height < 48) return null;
    const dpr = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * dpr), pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const [start, end] = timeRange;
    const [low, high] = bounds;
    const spacing = fixedTicks ? 0 : Math.max(10 ** -digits, tickSpacing(high - low, height >= 125 ? 4 : 2));
    const bottom = fixedTicks ? low : Math.floor(low / spacing + 1e-10) * spacing;
    const top = fixedTicks ? high : Math.ceil(high / spacing - 1e-10) * spacing;
    const ticks = fixedTicks || Array.from(
      {length: Math.round((top - bottom) / spacing) + 1}, (_, index) => bottom + index * spacing,
    );
    ctx.font = '10px "IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace';
    const labels = ticks.map(v => formatValue(v, digits));
    const left = Math.ceil(Math.max(...labels.map(s => ctx.measureText(s).width))) + 9;
    const right = width - 8, plotTop = 7, plotBottom = height - 18;
    const x = t => left + (t - start) * (right - left) / (end - start);
    const y = value => plotBottom - (value - bottom) * (plotBottom - plotTop) / (top - bottom);

    ctx.lineWidth = 1;
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (let i = 0; i < ticks.length; i++) {
      const position = y(ticks[i]);
      ctx.beginPath();
      ctx.moveTo(left, position);
      ctx.lineTo(right, position);
      ctx.strokeStyle = Math.abs(ticks[i]) < 1e-10 ? colors.zero : colors.grid;
      ctx.stroke();
      ctx.fillStyle = colors.label;
      ctx.fillText(labels[i], left - 6, position);
    }

    const stride = Math.max(1, Math.ceil(tickSpacing(end - start, width < 250 ? 2 : 4)));
    ctx.textBaseline = "bottom";
    for (let t = Math.ceil(start / stride) * stride; t <= end; t += stride) {
      const position = x(t);
      ctx.textAlign = right - position < 12 ? "right" : "center";
      ctx.fillText(String(t), position, height - 1);
    }
    return {ctx, x, y};
  }

  function line(plot, points, color, {stairs = false, dash = [], endpoint = false} = {}) {
    if (!points.length) return;
    const {ctx, x, y} = plot;
    ctx.beginPath();
    ctx.moveTo(x(points[0][0]), y(points[0][1]));
    for (let i = 1; i < points.length; i++) {
      if (stairs) ctx.lineTo(x(points[i][0]), y(points[i - 1][1]));
      ctx.lineTo(x(points[i][0]), y(points[i][1]));
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = "round";
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
    if (endpoint || points.length === 1) {
      const [t, value] = points[points.length - 1];
      ctx.beginPath();
      ctx.arc(x(t), y(value), 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    }
  }

  function fillMarker(plot, t, price, units, isBuy) {
    if (!units) return;
    const {ctx, x, y} = plot;
    const px = x(t), py = y(price);
    const r = Math.min(5.5, 2.5 + Math.sqrt(units));
    const sign = isBuy ? 1 : -1;
    ctx.beginPath();
    ctx.moveTo(px, py - sign * r);
    ctx.lineTo(px + r, py + sign * r * 0.7);
    ctx.lineTo(px - r, py + sign * r * 0.7);
    ctx.closePath();
    ctx.fillStyle = isBuy ? colors.bid : colors.ask;
    ctx.fill();
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
  }

  function drawPolicyCharts(canvases, episode, step, side) {
    const {frames, horizon, inventory_limit: limit, initial_mid: initialMid, tick_size: tick} = episode;
    const history = frames.slice(0, step);
    const span = Math.min(40, horizon);
    const start = Math.max(0, step - span);
    const recent = history.slice(start);
    const prices = recent.flatMap(f => [f.mid_before, f.dqn.bid, f.dqn.ask, f.fixed.bid, f.fixed.ask]);
    if (start === 0) prices.push(initialMid);
    const quotePlot = axes(canvases.quotes, [start, start + span], valueRange(prices, tick), 2);
    if (quotePlot) {
      const mids = recent.map(f => [f.step, f.mid_before]);
      if (start === 0) mids.unshift([0, initialMid]);
      line(quotePlot, mids, colors.mid, {dash: [3, 3]});
      line(quotePlot, recent.map(f => [f.step, f[side].bid]), colors.bid);
      line(quotePlot, recent.map(f => [f.step, f[side].ask]), colors.ask);
      for (const f of recent) {
        fillMarker(quotePlot, f.step, f[side].bid, f[side].bought, true);
        fillMarker(quotePlot, f.step, f[side].ask, f[side].sold, false);
      }
    }

    const allTime = [0, horizon];
    const inventory = axes(canvases.inventory, allTime, [-limit, limit], 0, [-limit, 0, limit]);
    if (inventory) {
      line(inventory, [[0, 0], ...history.map(f => [f.step, f[side].inventory])], colors.history,
        {stairs: true, endpoint: true});
    }
    const pnls = [0, ...history.flatMap(f => [f.dqn.pnl, f.fixed.pnl])];
    const pnl = axes(canvases.pnl, allTime, valueRange(pnls, 2 * tick), 2);
    if (pnl) line(pnl, [[0, 0], ...history.map(f => [f.step, f[side].pnl])], colors.history, {endpoint: true});
  }

  window.drawPolicyCharts = drawPolicyCharts;
})();
