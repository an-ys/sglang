import argparse
import json
import os
from pathlib import Path
from pprint import pprint

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# from plot.plot_utils import plot
from visualize_sglang import (get_req_rate_over_time, get_throughput_over_time, get_service_over_time,
                       get_response_time_over_time,
                       FONTSIZE, MARKERSIZE, legend_x, legend_y, ylabel_x, ylabel_y)

FIG_PATH = Path().resolve().parent / "figures"
RESULTS_PATH = Path().resolve().parent / "results"

def plot(names, x, ys, x_label, y_label, figname, baseline):
    FONTSIZE = 26
    MARKERSIZE = 8
    legend_x = 0.5
    legend_y = 1.1
    ylabel_x = -0.16
    ylabel_y = 0.5
    markers = ['v','s','o','+','s','D', 'P','X']

    legends = []
    curves = []
    fig, ax = plt.subplots()
    for i, (name, y) in enumerate(zip(names, ys)):
        curves.append(ax.plot(x, y, color=f"C{i}", marker=markers[i], markersize=MARKERSIZE)[0])
        legends.append(name)

    ax.grid(True, linestyle='-', linewidth=0.5, alpha=0.5, color="black")
    y_format = StrMethodFormatter("{x:.1f}")

    ax.set_xlim(0)
    ax.set_ylim(0)
    ax.set_xlabel(x_label, fontsize=FONTSIZE)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE, length=2, width=1)
    ax.yaxis.set_major_formatter(y_format)
    fig.legend(curves, legends, loc="upper center", bbox_to_anchor=(legend_x, legend_y),
               ncol=len(legends) // min(2, len(legends) // 4 + 1), fontsize=FONTSIZE - 2)
    fig.text(ylabel_x, ylabel_y, y_label, va='center', rotation='vertical', fontsize=FONTSIZE)
    fig.subplots_adjust(wspace=0.2)

    # Save figure
    fig.set_size_inches((6, 4))

    FIG_PATH.mkdir(parents=True, exist_ok=True)

    figname = FIG_PATH / f"{baseline}_{figname}.pdf"
    plt.savefig(figname, bbox_inches="tight")
    print(f"Saved figure to {figname}")


if __name__ == "__main__":
    baselines = ["vtc", "fcfs", "dlpm"]
    
    # workloads = ["poisson_short_long_2", "increase", "overload", "proportional", "poisson_short_long", "on_off_overload", "on_off_less", "dist_shift"]
    workloads = ["overload"]

    for baseline in baselines:
        for workload in workloads:
            exps = []

            input = RESULTS_PATH / f"{baseline}_{workload}.jsonl"

            if not input.exists():
                print(f"SKIP -- {input} not exists")
                continue
            elif not input.is_file():
                print(f"SKIP -- {input} is not a file")
                continue

            with input.open("r") as f:
                lines = f.readlines()
                for line in lines:
                    exps.append({})
                    exps[-1]["config"] = json.loads(line)["config"]
                    exps[-1]["result"] = json.loads(line)["result"]

            # get data points
            for i, exp in enumerate(exps):
                config = exp["config"]
                result = exp["result"]

                responses = result["responses"]
                T = max([response["req_time"] for response in responses])
                if workload != "dist_shift":
                    T = 600
                num_x = 30
                if workload == "proportional":
                    num_x = 20
                window = 60
                x_ticks = [T / num_x * i for i in range(num_x)]

                users = sorted(list(set([response["user_id"] for response in responses])))

                metrics = {
                    "req_rate": { "fig_name": "Request Rate (token/s)", "function": get_req_rate_over_time },
                    "throughput": { "fig_name": "Throughput (token/s)", "function": get_throughput_over_time },
                    "service": { "fig_name": "Service", "function": get_service_over_time },
                    "response_time": { "fig_name": "Response Time (s)", "function": get_response_time_over_time }
                }

                for metric_name, metric_dict in metrics.items():
                    plot(users, x_ticks, metric_dict["function"](responses, T, window, x_ticks, users),
                         "Time (s)", metric_dict["fig_name"], f"sec6.2_{workload}_{metric_name}_{i}", baseline)
