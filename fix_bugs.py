import re

# Fix 1: ARIMA residuals
f = open('models/classical/arima_model.py').read()
f = f.replace(
    'return self._result.resid.values',
    'return __import__("numpy").asarray(self._result.resid)'
)
open('models/classical/arima_model.py','w').write(f)
print("Fix 1 done: ARIMA residuals")

# Fix 2: GARCH predict horizon
f = open('models/classical/garch_model.py').read()
f = f.replace(
    'h = X if isinstance(X, int) else horizon',
    'h = X if (isinstance(X, int) and X > 1) else horizon'
)
# Fix 3: GARCH ES sign
f = f.replace(
    'es = -vol * stats.norm.pdf(q) / (1 - confidence) * np.sqrt(horizon)',
    'es = vol * stats.norm.pdf(q) / (1 - confidence) * np.sqrt(horizon)'
)
open('models/classical/garch_model.py','w').write(f)
print("Fix 2+3 done: GARCH predict + ES sign")

# Fix 4: Kalman spread
f = open('models/classical/kalman_model.py').read()
f = f.replace(
    'self._spreads.append(float(a - predicted_a))',
    'self._spreads.append(float(a) - float(predicted_a.ravel()[0]))'
)
f = f.replace(
    'spread = float(a - predicted_a)',
    'spread = float(a) - float(predicted_a.ravel()[0])'
)
open('models/classical/kalman_model.py','w').write(f)
print("Fix 4 done: Kalman spread")

# Fix 5: Risk manager bad import
f = open('risk/risk_manager.py').read()
f = f.replace(
    '        # Max open positions\n        from . import portfolio  # Avoid circular\n        max_positions = 8  # Default',
    '        # Max open positions\n        max_positions = 8'
)
# Fix 6: Drawdown halt - don't override nav when no positions
f = f.replace(
    '        # Update portfolio NAV\n        position_value = sum(\n            pos.quantity * pos.current_price for pos in self.positions.values()\n        )\n        self.nav = self.cash + position_value',
    '        # Update portfolio NAV\n        if self.positions:\n            position_value = sum(\n                pos.quantity * pos.current_price for pos in self.positions.values()\n            )\n            self.nav = self.cash + position_value'
)
open('risk/risk_manager.py','w').write(f)
print("Fix 5+6 done: RiskManager import + drawdown")

# Fix 7: RL env _execute_sell broken cash logic
f = open('models/rl/trading_env.py').read()
# Find the method and replace just the body using a regex
old_method = re.search(
    r'def _execute_sell\(self.*?(?=\n    def |\nclass |\Z)',
    f, re.DOTALL
)
if old_method:
    new_method = '''def _execute_sell(self, price: float, forced: bool = False):
        """Close long position or open short."""
        if self.position > 0:
            sell_price = self._apply_slippage(price, "sell")
            realised_pnl = (sell_price - self.entry_price) * self.position
            margin_returned = self.position * self.entry_price / self.max_leverage
            commission = self.position * sell_price * self.commission_pct
            self.cash = self.cash + margin_returned + realised_pnl - commission
            self.total_commission += commission
            self.position = 0.0
            self.entry_price = 0.0
            self.position_value = 0.0
        elif not forced:
            short_price = self._apply_slippage(price, "sell")
            margin_used = max(self.cash / self.max_leverage, 0)
            units = margin_used * self.max_leverage / (short_price + 1e-8)
            commission = margin_used * self.commission_pct
            self.cash -= margin_used + commission
            self.position = -units
            self.entry_price = short_price
            self.total_commission += commission
            self.total_trades += 1'''
    f = f[:old_method.start()] + new_method + f[old_method.end():]
    open('models/rl/trading_env.py','w').write(f)
    print("Fix 7 done: RL env _execute_sell")
else:
    print("Fix 7 SKIPPED: method not found (may already be patched)")

print("\nAll fixes applied. Run: pytest tests/test_models.py -v")