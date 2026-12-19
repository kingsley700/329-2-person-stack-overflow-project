# 329-2-Person-Stack-Overflow-Project

A Stack Overflow network analysis project for COSC 329, developed by a team of two. The project explores Stack Overflow user interactions through network graphs, Bloom's Taxonomy, neural networks, toxicity detection, and lemmatization.

## Important Note: API Key Required

To retrieve data from Stack Overflow, you will need a Stack Exchange API key.

1. Obtain an API key from [Stack Apps – Applications](https://stackapps.com/applications).
2. Create a `.env` file in the root project directory.
3. Add the following line, replacing `insertkeyhere` with your API key:

```env
SE_API_KEY=insertkeyhere
```

## Prerequisites

The following software must be installed:

- [Python](https://www.python.org/downloads/)
- pip (included with most Python installations)
- [Visual Studio Code](https://code.visualstudio.com/) (recommended)

**Note:** If Python is not installed, download and install it first. Make sure to select **Add Python to PATH** during installation.

## Setup

It is recommended to run this project using Visual Studio Code.

### 1. Open the Project Directory

Open a terminal in the root project directory. Your terminal should be located somewhere similar to:

```powershell
SYSTEMFILEPATH\329-2-person-stack-overflow-project>
```

The folder name may differ depending on where you cloned or saved the repository.

### 2. Create a Virtual Environment

It is recommended to use a virtual environment to keep project dependencies separate from other Python installations.

Run:

```powershell
py -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Once activated, `(.venv)` should appear at the beginning of your terminal.

### 3. Install Dependencies

Run the following command to install the required Python packages:

```powershell
python -m pip install -r docs/requirements.txt
```

If the virtual environment is not activated, you can use:

```powershell
py -m pip install -r docs/requirements.txt
```

### 4. Configure Your API Key

Make sure you have created your `.env` file and added your Stack Exchange API key as described above.

# Running the Project

The project is divided into three main stages:

1. **Getting the Data** – Retrieve Stack Overflow data and perform initial preprocessing.
2. **Preparing the Data** – Generate the CSV files required for analysis and visualization.
3. **Plotting the Data** – Generate network graphs and visualizations.

## 1. Getting the Data

This is a required first step before preparing or plotting the data.

The `/setup` directory contains the scripts responsible for retrieving and initially processing Stack Overflow data. Raw and processed data are also stored in this directory.

### Retrieve Stack Overflow Data

Once you have configured your API key, run:

```powershell
py setup/get_data.py
```

This script retrieves data from Stack Overflow.

By default, it collects a reasonable amount of data. However, several variables within the script can be adjusted to increase or decrease the amount of data retrieved.

### Preprocess the Data

Once the data has been retrieved, you should see a `users.csv` file inside `/setup/data files`.

To preprocess the retrieved data, run:

```powershell
py setup/preproc.py
```

This script processes the retrieved Stack Overflow data and prepares the CSV files used by the graphing and analysis scripts.

## 2. Preparing the Data

The preparation scripts require correctly generated source data. See [Getting the Data](#1-getting-the-data).

Each plotting script has its own corresponding preparation script. You must run the preparation script before running its plotting script.

Preparation scripts also contain configurable variables near the top of the file, allowing you to modify the data used in the resulting visualizations.

### Prepare Network Graph Data

Before running `plot_data.py`, execute:

```powershell
py graphing/prep_data.py
```

This generates three CSV files in `graphing/data/prepped_data_basic`:

| File | Description |
|---|---|
| `edges.csv` | Contains edge weights representing connections between users. |
| `network_metrics.csv` | Contains network metrics for each node, including in-degree centrality, out-degree centrality, hub value, and authority value. |
| `users.csv` | Contains the user data, updated with question and answer counts. |

It also generates a PNG in `graphing/plots`:

- `user_interaction_network.png`

### Prepare Bloom's Taxonomy Data

To prepare the Bloom's Taxonomy data, run:

```powershell
py graphing/prep_blooms.py
```

This processes the question verbs and Bloom's Taxonomy classifications to generate the data used for Bloom's Taxonomy analysis and visualizations.

The Bloom's verb classification uses the seed verb list, WordNet synonyms, and manually specified fallback verbs.

### Prepare Toxicity Data

To prepare the toxicity analysis data, run:

```powershell
py graphing/prep_toxic.py
```

This prepares the data used for toxicity analysis and visualizations.

## 3. Plotting the Data

Plotting scripts require prepared data. See [Preparing the Data](#2-preparing-the-data).

### Generate the Network Graph

To generate the basic network graph, run:

```powershell
py graphing/plot_data.py
```

Make sure you have already executed:

```powershell
py graphing/prep_data.py
```

The resulting visualization displays the network of connections between Stack Overflow users using the generated edge data.

To generate a larger graph, increase the `TARGET_NODES` variable near the top of `graphing/plot_data.py`.

If you get a graph with a root node, change `SEED_NUM` near the top of the file.

### Generate Bloom's Taxonomy Visualizations

To generate the Bloom's Taxonomy visualizations, run:

```powershell
py graphing/plot_blooms.py
```

Make sure you have already executed:

```powershell
py graphing/prep_blooms.py
```

### Generate Toxicity Visualizations

To generate the toxicity visualizations, run:

```powershell
py graphing/plot_toxic.py
```

Make sure you have already executed:

```powershell
py graphing/prep_toxic.py
```

### Analyze Toxicity

Make sure to execute prep_blooms.py and prep_toxic.py first

To run the toxicity analysis, execute:

```powershell
py graphing/analyze_toxicity.py
```

## 4. Running Tests

The project includes automated tests in the `/tests` directory.

Make sure your virtual environment is activated and the project dependencies have been installed.

To run all tests:

```powershell
python -m pytest tests -v
```

The `conftest.py` file automatically adds the `setup` and `graphing` directories to the Python import path.

## Project Structure

The project is organized into two main folders: one for data retrieval and preprocessing, and another for preparing, analyzing, and interpreting the data.

- `setup/` – Contains scripts for retrieving Stack Overflow data and initially processing it.
  - `get_data.py` – Retrieves data from Stack Overflow.
  - `preproc.py` – Preprocesses the retrieved data.
  - `data files/` – Contains raw and processed CSV and JSON files.
- `graphing/` – Contains scripts for preparing, analyzing, and visualizing the data.
  - `prep_data.py` – Prepares basic network graph data.
  - `prep_blooms.py` – Prepares Bloom's Taxonomy data.
  - `prep_toxic.py` – Prepares toxicity data.
  - `analyze_toxicity.py` – Analyzes toxicity results.
  - `network.py` – Contains network graph functionality.
  - `plot_data.py` – Generates the basic network graph.
  - `plot_blooms.py` – Generates Bloom's Taxonomy visualizations.
  - `plot_toxic.py` – Generates toxicity visualizations.
- `tests/` – Contains automated tests.
- `docs/` – Contains project documentation and dependency requirements.

## Bug Status

No known bugs

### Other

some files may have long runtimes. If a file is taking too long, you can tweak it manually to decrease the time

This process has not been tested on systems other than Windows.

Data gathered and shown is too small to have multiple interactions between users.
A larger dataset may solve this, but it is untested.
