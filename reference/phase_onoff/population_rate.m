function y=population_rate(phase,s)
if any(~isfinite(s(:))) || any(s(:)<0 | s(:)>180), error('s must be finite and within 0–180 days'); end
x=s./180;
switch upper(phase)
case 'ON'
 y=0.707360020327672*exp(10.8320950596492*x.*(2*x + exp(x)).*exp(-exp(x)))./(819.023313962762*x + exp(x));
case 'OFF'
 y=(x + 0.229879013235385).*exp(-2.75170509994837*exp(-38.8065242029652*x)).*exp(-0.30330487424903*exp(x));
otherwise
 error('phase must be ON or OFF');
end
end
