function x0 = dryband_width(P)
%DRYBAND_WIDTH Total dry-band width [cm] (sum of the series dry bands).
%   Disc string : about 1.0 cm around the pin of each disc
%   Composite   : about 0.5 cm on the trunk between each pair of sheds
if strcmp(P.family,'cap_pin')
    x0 = 1.0*P.n_units;
else
    x0 = 0.5*P.n_sheds;
end
end
