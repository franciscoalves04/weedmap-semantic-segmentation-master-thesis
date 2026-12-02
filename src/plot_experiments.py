import os
import pandas as pd
import matplotlib.pyplot as plt
import glob

def process_experiments(experiments_dir):
    if not os.path.exists(experiments_dir):
        print(f"Error: Directory '{experiments_dir}' not found.")
        return

    csv_files = glob.glob(os.path.join(experiments_dir, "**", "*.csv"), recursive=True)

    if not csv_files:
        print("No CSV files found inside experiments directory.")
        return

    summary_data = []

    # Configuração para o gráfico comparativo global
    plt.figure(figsize=(10, 6))

    for csv_path in csv_files:
        parent_dir_name = os.path.basename(os.path.dirname(csv_path))
        file_name = os.path.basename(csv_path)
        
        exp_name = parent_dir_name if parent_dir_name != "experiments" else file_name.replace("training_log_", "").replace(".csv", "")

        print(f"Processing experiment: {exp_name}")

        try:
            df = pd.read_csv(csv_path)

            required_cols = {'Epoch', 'Train_Loss', 'Val_Loss'}
            if not required_cols.issubset(df.columns):
                print(f"Warning: File {file_name} missing required columns. Skipped.\n")
                continue

            # Identify the best epoch based on the minimum validation loss
            best_row = df.loc[df['Val_Loss'].idxmin()]
            best_epoch = int(best_row['Epoch'])
            best_val_loss = best_row['Val_Loss']
            corresponding_train_loss = best_row['Train_Loss']

            summary_data.append({
                'Experiment': exp_name,
                'Best_Epoch': best_epoch,
                'Min_Val_Loss': best_val_loss,
                'Train_Loss': corresponding_train_loss
            })

            # Plot individual experiment
            plt.figure(figsize=(8, 5))
            plt.plot(df['Epoch'], df['Train_Loss'], label='Train Loss', color='blue', linewidth=1.5)
            plt.plot(df['Epoch'], df['Val_Loss'], label='Val Loss', color='red', linewidth=1.5)

            plt.title(f'Loss Evolution - {exp_name}', fontsize=12)
            plt.xlabel('Epoch', fontsize=10)
            plt.ylabel('Loss', fontsize=10)
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.legend(fontsize=10)
            plt.tight_layout()

            save_plot_path = os.path.join(os.path.dirname(csv_path), f'loss_plot_{exp_name}.png')
            plt.savefig(save_plot_path, dpi=300)
            plt.close()

            print(f"Plot saved to: {save_plot_path}")
            print(f"Best Epoch for {exp_name}: Epoch {best_epoch} (Val Loss: {best_val_loss:.4f})\n")

        except Exception as e:
            print(f"Error reading {csv_path}: {e}\n")

    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        
        # Save summary report to CSV
        summary_csv_path = os.path.join(experiments_dir, "experiments_summary.csv")
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"Summary CSV saved to: {summary_csv_path}")

        print("="*50)
        print("SUMMARY OF BEST EPOCHS PER EXPERIMENT")
        print("="*50)
        print(summary_df.to_string(index=False))
        print("="*50)

if __name__ == "__main__":
    PATH_EXPERIMENTS = "./experiments"
    process_experiments(PATH_EXPERIMENTS)