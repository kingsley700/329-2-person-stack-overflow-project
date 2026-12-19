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

**Note:** If Python is not installed, download and install it first. Make sure to select **Add Python to PATH** during installation.

## Setup

It is recommended to run this project using [Visual Studio Code](https://code.visualstudio.com/).

### 1. Open the Project Directory

Open a terminal in the root project directory. Your terminal should be located somewhere similar to:

```powershell
SYSTEMFILEPATH\329-2-person-stack-overflow-project>
```

The folder name may differ depending on where you cloned or saved the repository.

### 2. Install Dependencies

Run the following command to install the required Python packages:

```powershell
pip install -r docs/requirements.txt
```

If the above command does not work, try:

```powershell
py -m pip install -r docs/requirements.txt
```

### 3. Configure Your API Key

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

Once the data has been retrieved, you should see a `users.csv` file inside `/setup/datafiles`.

To preprocess the retrieved data, run:

```powershell
py setup/preproc.py
```

**TODO: ADD EXPLANATION OF PREPROCESSING**

Explain what preprocessing does, what changes it makes to the retrieved data, and what files it produces.

## 2. Preparing the Data

The preparation scripts require a correctly generated `users.csv` file. See [Getting the Data](#1-getting-the-data).

Each plotting script has its own corresponding preparation script. You must run the preparation script before running its plotting script.

Preparation scripts also contain configurable variables near the top of the file, allowing you to modify the data used in the resulting visualizations.

### Prepare Network Graph Data

Before running `plot_data.py`, execute:

```powershell
py graphing/prep_data.py
```

This generates three CSV files in graphing\data\prepped_data_basic:

| File | Description |
|---|---|
| `edges.csv` | Contains edge weights representing connections between users. |
| `network_metrics.csv` | Contains network metrics for each node, including in-degree centrality, out-degree centrality, hub value, and authority value. |
| `users.csv` | Contains the user data, updated with question and answer counts. |

it also makes a png at graphing\plots

user_interaction_network.png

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

If you get a graph with a root node, change SEED_NUM near the top


## Project Structure

the project is organized into 2 seperate folders. one for data retrival and proccecing, and another for getting data while interperting results


## bug status
Main
data gathered and shown is too small to have mutiple interaction between users. 
larger may solve this, but it is untested. 


other
this procecess has not been tested on systems other than windows. 
