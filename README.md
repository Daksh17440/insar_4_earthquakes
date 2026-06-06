# QGIS InSAR Earthquake Modelling Plugin 🌍🛰️

![QGIS Version](https://img.shields.io/badge/QGIS-3.x-green.svg)
![Python Version](https://img.shields.io/badge/Python-3.x-blue.svg)
![License](https://img.shields.io/badge/License-GPL%20v2.0-orange.svg)

An interactive QGIS plugin designed for geoscience researchers and students to perform **forward modelling of earthquake surface deformation**. By implementing the **Okada (1985)** analytical solution, this tool allows users to generate synthetic wrapped InSAR phase models and visually compare them side-by-side with observed interferograms directly within QGIS.

## ✨ Features

* **Interactive Fault Tracing:** Use a custom map tool to click and draw a fault trace directly on your QGIS map canvas. Drag the endpoints or midpoint to adjust the strike and length dynamically.
* **Real-time Forward Modelling:** Adjust fault parameters using intuitive sliders and instantly see the simulated wrapped interferogram update.
  * **Parameters:** Strike (0-360°), Dip (1-89°), Rake (-180 to 180°), Length (km), Slip (m), and Depth (km).
* **Observed vs. Simulated Comparison:** Load a real wrapped interferogram raster (e.g., Sentinel-1) from your QGIS layers panel. The plugin automatically crops and displays the exact bounding box for a 1:1 visual comparison.
* **Live Metrics:** Automatically calculates and displays fault classification (e.g., Normal, Reverse, Strike-Slip), Seismic Moment (M0), and Moment Magnitude (Mw) based on your inputs.
* **High-Resolution Export:** Save your analysis as a publication-ready, side-by-side PNG comparing the observed and modeled phase, complete with a comprehensive metadata footer detailing your exact parameters.

## 🚀 Installation
1. Download zip to your local drive
2. Open QGIS
3. Go to **Plugins > Manage and Install Plugins > Install from ZIP**
4. Browse the zip and select it

**OR**

1. Download or clone this repository to your local machine.
2. Locate your QGIS Python plugins directory:
   * **Windows:** `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins`
   * **Linux:** `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins`
   * **macOS:** `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins`
3. Copy the `insar_earthquake_modelling` folder into the `plugins` directory.
4. Restart QGIS.
5. Go to **Plugins > Manage and Install Plugins...**, find **InSAR Forward Modelling**, and check the box to enable it.

## 💻 Usage

1. **Load Data:** Add your unwrapped or wrapped InSAR raster layer to the QGIS map canvas.
2. **Launch Plugin:** Click the plugin icon in the toolbar to open the dock widget.
3. **Select Raster:** Choose your observed interferogram from the "Interferogram" dropdown in the top bar.
4. **Draw Fault:** Click the **Draw Fault Trace** button on the left sidebar. Click twice on the map canvas to set your initial fault trace (Point A to Point B).
5. **Tune Parameters:** Use the top sliders to adjust the Dip, Rake, Slip, and Depth. Watch the Forward Model canvas update in real-time.
6. **Export:** Once you have a matching model, click **Save PNG** to export a high-DPI image of your results.

## 📦 Dependencies

This plugin relies on standard QGIS libraries alongside:
* `numpy`
* `scipy`
* `matplotlib`

*(Note: These are typically bundled with standard QGIS installations. No external pip installs are usually required).*

## 👨‍💻 Author

**Daksh Gogna** (@Daksh17440)
*Geophysical Technology, IIT Roorkee*
