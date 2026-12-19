function P_kPa = pressure_from_altitude(h_m)
%PRESSURE_FROM_ALTITUDE Standard atmosphere (ISA) pressure [kPa], h [m].
P_kPa = 101.325 * (1 - 2.25577e-5*h_m).^5.25588;
end
