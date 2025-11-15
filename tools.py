import numpy as np
import matplotlib.pyplot as plt
from ipywidgets import interact, interactive, VBox, HBox, FloatSlider, Checkbox, Output, Dropdown
from IPython.display import display, clear_output

def trapezoid_lightcurve(t, depth=0.01, duration=2.0, ingress_frac=0.12):
    t = np.asarray(t)
    T14 = duration
    T_ing = ingress_frac * T14
    T23 = T14 - 2*T_ing
    flux = np.ones_like(t, dtype=float)
    x = np.abs(t)
    half_T14 = T14/2.0
    half_T23 = max(T23/2.0, 0.0)
    outside = x >= half_T14
    flat = x <= half_T23
    ramp = (~outside) & (~flat)
    flux[outside] = 1.0
    flux[flat] = 1.0 - depth
    ramp_pos = (x[ramp] - half_T23) / (half_T14 - half_T23 + 1e-12)
    flux[ramp] = (1.0 - depth) + depth * ramp_pos
    return flux

def rayleigh_scattering(lambda_um, thickness=0.05, alpha=4.0, lambda_ref=0.55):
    lam = np.asarray(lambda_um)
    return thickness * (lambda_ref / (lam + 1e-9))**alpha

def transmission_radius(lambda_um, Rp0=1.0, thickness=0.1, alpha=4.0, lambda_ref=0.55):
    lam = np.asarray(lambda_um)
    return Rp0 + rayleigh_scattering(lam, thickness=thickness, alpha=alpha, lambda_ref=lambda_ref)


def gaussian(x, mu, sigma, amp):
    return amp * np.exp(-0.5*((x-mu)/(sigma+1e-12))**2)

def gas_features(lambda_um, gas='H2O', amp=0.08):
    lam = np.asarray(lambda_um)
    out = np.zeros_like(lam, dtype=float)
    if gas.upper() == 'H2O':
        out += gaussian(lam, 2.7, 0.10, amp)
        out += gaussian(lam, 3.2, 0.12, 0.7*amp)
    elif gas.upper() == 'CH4':
        out += gaussian(lam, 3.3, 0.10, amp)
    elif gas.upper() == 'CO2':
        out += gaussian(lam, 4.3, 0.12, amp)
    return out

def transmission_radiuss(lambda_um, Rp0=4.0, scatter_amp=0.0, scatter_alpha=4.0,
                        h2o_amp=0.0, ch4_amp=0.0, co2_amp=0.0):
    lam = np.asarray(lambda_um)
    Rp = Rp0 * np.ones_like(lam, dtype=float)
    if scatter_amp != 0.0:
        Rp += rayleigh_scattering(lam, thickness=scatter_amp, alpha=scatter_alpha, lambda_ref=0.55)
    if h2o_amp != 0.0:
        Rp += gas_features(lam, 'H2O', amp=h2o_amp)
    if ch4_amp != 0.0:
        Rp += gas_features(lam, 'CH4', amp=ch4_amp)
    if co2_amp != 0.0:
        Rp += gas_features(lam, 'CO2', amp=co2_amp)
    return Rp

def make_mystery_datasets():
    rng = np.random.default_rng(42)
    lam = np.array([2.5, 2.7, 3.0, 3.3, 3.6, 4.3, 4.5, 4.8, 5.0])
    base = 4.0
    configs = [
        dict(name="A: H2O dominante", params=dict(Rp0=base, h2o_amp=0.10, ch4_amp=0.0, co2_amp=0.0)),
        dict(name="B: CH4 dominante", params=dict(Rp0=base, h2o_amp=0.0,  ch4_amp=0.12, co2_amp=0.0)),
        dict(name="C: CO2 dominante", params=dict(Rp0=base, h2o_amp=0.0,  ch4_amp=0.0,  co2_amp=0.12)),
        dict(name="D: Mélange H2O + CO2", params=dict(Rp0=base, h2o_amp=0.08, ch4_amp=0.0, co2_amp=0.08)),
    ]
    datasets = []
    for cfg in configs:
        model = transmission_radiuss(lam, **cfg["params"])
        noise = rng.normal(0, 0.03, size=lam.size)
        obs = model + noise
        datasets.append(dict(name=cfg["name"], lambda_um=lam, obs_Rp=obs, true_params=cfg["params"]))
    return datasets

MYSTERY_DATASETS = make_mystery_datasets()

def palette_k():
    return ['tab:blue','tab:cyan','tab:green','tab:olive','gold','orange','tab:red','firebrick']
#===================================================================================================
#===================================================================================================
def activity2():
    t = np.linspace(-1.5, 1.5, 1200)
    out = Output()

    @interact(t0=FloatSlider(value=0.0, min=-1.5, max=1.5, step=0.01, description="Time (h)"),
              Rp_Earth=FloatSlider(value=1.0, min=0.5, max=3.0, step=0.05, description="Radius (Re)"),
              Rs_Earth=FloatSlider(value=10.0, min=5.0, max=20.0, step=0.5, description="Star radius (Re)"),
              duration=FloatSlider(value=2.0, min=1.0, max=3.0, step=0.05, description="T14 (h)"),
              ingress_frac=FloatSlider(value=0.12, min=0.05, max=0.25, step=0.01, description="Ingress frac"))
    def _run(t0, Rp_Earth, Rs_Earth, duration, ingress_frac):
        with out:
            clear_output(wait=True)
            rp_over_rs = (Rp_Earth / Rs_Earth)
            # Lightcurve
            t = np.linspace(-1.5, 1.5, 1200)
            flux = trapezoid_lightcurve(t, depth=rp_over_rs**2, duration=duration, ingress_frac=ingress_frac)
            fig = plt.figure(figsize=(6,4))
            ax = fig.add_subplot(111)
            ax.plot(t, 100*flux)
            mid_flux = trapezoid_lightcurve(np.array([0.0]), depth=rp_over_rs**2, duration=duration, ingress_frac=ingress_frac)[0]
            ax.scatter([0.0],[100*mid_flux], s=80, color='tab:green')
            ax.set_xlabel("Time from Central Transit (hours)")
            ax.set_ylabel("Brightness (%)")
            ax.set_title("Lightcurve")
            plt.show()
            # Star View
            Rs = 1.0
            rp = rp_over_rs * Rs
            xmin, xmax = -1.2, 1.2
            x = xmin + (t0 + duration/2.0) * (xmax - xmin) / (duration + 1e-12)
            y = 0.0
            fig2 = plt.figure(figsize=(6,6))
            ax2 = fig2.add_subplot(111)
            for r, a in zip(np.linspace(Rs, 0, 60), np.linspace(0.3, 1.0, 60)):
                circ = plt.Circle((0,0), r, color='yellow', alpha=a, ec='none')
                ax2.add_patch(circ)
            planet = plt.Circle((x,y), rp, color='black', fill=True)
            ax2.add_patch(planet)
            ax2.set_aspect('equal', adjustable='box')
            ax2.set_xlim(-1.3, 1.3); ax2.set_ylim(-1.3, 1.3)
            ax2.set_xlabel("X Distance (Earth Radii)")
            ax2.set_ylabel("Y Distance (Earth Radii)")
            ax2.set_title("Star View")
            plt.show()
    display(out)

def activity3():
    lam_points = np.array([0.45, 0.50, 0.55, 0.58, 0.60, 0.62, 0.63, 0.65])
    colors = palette_k()
    out = Output()
    @interact(Rp0=FloatSlider(value=1.0, min=0.5, max=2.0, step=0.02, description="Base radius (Re)"),
              thickness=FloatSlider(value=0.30, min=0.0, max=0.6, step=0.01, description="Atmospheric Thickness"),
              alpha=FloatSlider(value=4.0, min=1.0, max=6.0, step=0.1, description="Alpha"))
    def _run(Rp0, thickness, alpha):
        with out:
            clear_output(wait=True)
            Rp_vals = transmission_radius(lam_points, Rp0=Rp0, thickness=thickness, alpha=alpha, lambda_ref=0.55)
            # Planet View
            fig = plt.figure(figsize=(6,6))
            ax = fig.add_subplot(111)
            core = plt.Circle((0,0), max(Rp0*0.8, 0.1)/Rp0, color='black', fill=True)
            ax.add_patch(core)
            for r,c in zip(Rp_vals, colors):
                ring = plt.Circle((0,0), r/Rp0, fill=False, ec=c, lw=2.0)
                ax.add_patch(ring)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4)
            ax.set_xlabel("X Size (Earth Radii)"); ax.set_ylabel("Y Size (Earth Radii)")
            ax.set_title("Planet View")
            plt.show()
            # Spectrum Plot
            lam_dense = np.linspace(0.40, 0.70, 300)
            Rp_dense = transmission_radius(lam_dense, Rp0=Rp0, thickness=thickness, alpha=alpha, lambda_ref=0.55)
            fig2 = plt.figure(figsize=(6,4))
            ax2 = fig2.add_subplot(111)
            ax2.plot(lam_dense, Rp_dense, alpha=0.6)
            for lam, rp, c in zip(lam_points, Rp_vals, colors):
                ax2.scatter([lam],[rp], s=80, color=c, edgecolors='black', linewidths=0.5)
            ax2.set_xlabel("Wavelength (microns)"); ax2.set_ylabel("Radius (Earth Radii)")
            ax2.set_title("Spectrum Plot")
            plt.show()
            # Multi-colored Lightcurves
            t = np.linspace(-1.2, 1.2, 800)
            fig3 = plt.figure(figsize=(6,4))
            ax3 = fig3.add_subplot(111)
            for lam, rp, c in zip(lam_points, Rp_vals, colors):
                depth = ( (rp/10.0) )**2
                flux = trapezoid_lightcurve(t, depth=depth, duration=2.0, ingress_frac=0.12)
                ax3.plot(t, 100*flux, color=c, label=f"{lam:.2f} μm")
            ax3.set_xlabel("Time (hours)"); ax3.set_ylabel("Relative Brightness (%)")
            ax3.set_title("Lightcurve Plot (multi-colored)")
            ax3.legend(ncol=2, fontsize=8)
            plt.show()
    display(out)


def activity4():
    lam = np.array([2.50, 2.78, 3.06, 3.33, 3.61, 3.89, 4.17, 4.72, 5.00])
    cols = ['#2E5ECC','#3A84C4','#4FB0B0','#79B86C','#C6C04D','#E0A53A','#CC5B39','#8B3B3B','#4C1D1D']
    t = np.linspace(-1.2, 1.2, 900)
    duration = 2.0; ingress_frac = 0.12; Rs_Earth = 10.0
    sliders = [FloatSlider(value=1.50, min=0.8, max=2.2, step=0.01, description=f"Radius (Re) at {w:.2f} μm") for w in lam]
    out = Output()
    def redraw(*args):
        with out:
            clear_output(wait=True)
            offsets = np.linspace(0, 15, len(lam))[::-1]
            fig = plt.figure(figsize=(7,7))
            ax = fig.add_subplot(111)
            for i,(w,sl,off,c) in enumerate(zip(lam, sliders, offsets, cols)):
                rp = sl.value
                depth = (rp / Rs_Earth)**2
                flux = trapezoid_lightcurve(t, depth=depth, duration=duration, ingress_frac=ingress_frac)
                ax.plot(t, 100*flux + off, color=c)
                rng = np.random.default_rng(123+i)
                pts_t = np.linspace(-1.0, 1.0, 60)
                pts_flux = np.interp(pts_t, t, 100*flux) + off + rng.normal(0, 0.08, size=pts_t.size)
                ax.scatter(pts_t, pts_flux, s=8, color=c, edgecolors='black', linewidths=0.1)
            ax.set_xlabel("Time (hours)"); ax.set_ylabel("Relative Brightness (%) + Offset")
            ax.set_title("Lightcurve Plot (stacked)")
            plt.show()
            fig2 = plt.figure(figsize=(7,3.8))
            ax2 = fig2.add_subplot(111)
            vals = [s.value for s in sliders]
            ax2.plot(lam, vals, alpha=0.6)
            for w,val,c in zip(lam, vals, cols):
                ax2.scatter([w],[val], s=80, color=c, edgecolors='black', linewidths=0.3)
            ax2.set_xlabel("Wavelength (microns)"); ax2.set_ylabel("Radius (Earth Radii)")
            ax2.set_title("Spectrum Plot")
            plt.show()
    for s in sliders:
        s.observe(lambda change: redraw(), names='value')
    redraw()
    ui = VBox(sliders)
    display(HBox([ui]), out)

def activity5():
    lam_ir = np.linspace(2.5, 5.0, 300)
    @interact(show_h2o=Checkbox(value=True, description="H2O"),
              show_ch4=Checkbox(value=True, description="CH4"),
              show_co2=Checkbox(value=True, description="CO2"),
              Rp0=FloatSlider(value=4.0, min=1.0, max=15.0, step=0.1, description="Rayon base (Re)"),
              h2o_amp=FloatSlider(value=0.10, min=0.0, max=0.3, step=0.01, description="Amplitude H2O"),
              ch4_amp=FloatSlider(value=0.12, min=0.0, max=0.3, step=0.01, description="Amplitude CH4"),
              co2_amp=FloatSlider(value=0.12, min=0.0, max=0.3, step=0.01, description="Amplitude CO2"))
    def _run(show_h2o, show_ch4, show_co2, Rp0, h2o_amp, ch4_amp, co2_amp):
        Rp = Rp0*np.ones_like(lam_ir)
        if show_h2o: Rp += gas_features(lam_ir, 'H2O', amp=h2o_amp)
        if show_ch4: Rp += gas_features(lam_ir, 'CH4', amp=ch4_amp)
        if show_co2: Rp += gas_features(lam_ir, 'CO2', amp=co2_amp)

        fig = plt.figure(figsize=(6,4))
        ax = fig.add_subplot(111)
        ax.plot(lam_ir, Rp)
        ax.set_xlabel("Longueur d'onde (μm)")
        ax.set_ylabel("Rayon apparent (Re)")
        ax.set_title("Spectres de transmission (IR moyen)")
        plt.show()


def activity6():
    datasets = {d["name"]: d for d in MYSTERY_DATASETS}
    names = list(datasets.keys())
    lam_grid = np.linspace(2.5, 5.0, 300)

    @interact(dataset=Dropdown(options=names, value=names[0], description="Données"),
              Rp0=FloatSlider(value=4.0, min=1.0, max=15.0, step=0.1, description="Rayon base (Re)"),
              h2o_amp=FloatSlider(value=0.0, min=0.0, max=0.3, step=0.01, description="H2O amp"),
              ch4_amp=FloatSlider(value=0.0, min=0.0, max=0.3, step=0.01, description="CH4 amp"),
              co2_amp=FloatSlider(value=0.0, min=0.0, max=0.3, step=0.01, description="CO2 amp"))
    def _run(dataset, Rp0, h2o_amp, ch4_amp, co2_amp):
        d = datasets[dataset]
        lam_obs = d["lambda_um"]
        Rp_obs  = d["obs_Rp"]
        Rp_model_grid = transmission_radiuss(lam_grid, Rp0=Rp0, h2o_amp=h2o_amp, ch4_amp=ch4_amp, co2_amp=co2_amp)
        Rp_model_obs = transmission_radiuss(lam_obs,  Rp0=Rp0, h2o_amp=h2o_amp, ch4_amp=ch4_amp, co2_amp=co2_amp)
        rms = np.sqrt(np.mean((Rp_obs - Rp_model_obs)**2))

        fig = plt.figure(figsize=(6,4))
        ax = fig.add_subplot(111)
        ax.plot(lam_grid, Rp_model_grid, label="Modèle")
        ax.scatter(lam_obs, Rp_obs, label="Observations", s=30)
        ax.set_xlabel("Longueur d'onde (μm)")
        ax.set_ylabel("Rayon apparent (Re)")
        ax.set_title(f"{dataset} — ajustez les amplitudes\nÉcart RMS = {rms:.3f}")
        ax.legend()
        plt.show()
    
#print("Functions ready: activity2(), activity3(), activity5()")
