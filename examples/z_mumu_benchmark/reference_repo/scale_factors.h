#ifndef SCALE_FACTORS_H
#define SCALE_FACTORS_H

// Reference muon ID and isolation scale factor parameterization
inline const double MUON_SF_SYST_UNC = 0.015;

inline double muon_id_sf(double pt, double eta) {
    if (pt < 25.0) return 1.0;
    if (eta > 1.2 || eta < -1.2) return 0.985;
    return 0.992;
}

inline double muon_iso_sf(double pt) {
    if (pt > 45.0) return 0.997;
    return 0.993;
}

inline double total_muon_sf(double pt, double eta) {
    return muon_id_sf(pt, eta) * muon_iso_sf(pt);
}

#endif
