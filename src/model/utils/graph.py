import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def plot_metrics_interactive(csv_filename="training_metrics.csv"):
    print(f"Loading data from {csv_filename}...")
    
    try:
        df = pd.read_csv(csv_filename)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_filename}. Make sure the file is in the same directory.")
        return

    # Create the figure and subplots. 
    # We leave extra space at the bottom (bottom=0.15) for our interactive slider.
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    plt.subplots_adjust(bottom=0.15, hspace=0.3)
    fig.suptitle('Interactive VAE Training Loss Curves', fontsize=16, fontweight='bold')

    # Draw the initial static lines
    line1, = ax1.plot(df['Epoch'], df['Total_Loss'], color='#1f77b4', linewidth=2)
    ax1.set_title('Total Loss', fontweight='bold', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    line2, = ax2.plot(df['Epoch'], df['Recon_Loss'], color='#2ca02c', linewidth=2)
    ax2.set_title('Reconstruction Loss', fontweight='bold', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)

    line3, = ax3.plot(df['Epoch'], df['KL_Loss'], color='#d62728', linewidth=2)
    ax3.set_title('KL Loss', fontweight='bold', fontsize=12)
    ax3.set_xlabel('Epoch', fontweight='bold', fontsize=12)
    ax3.grid(True, linestyle='--', alpha=0.6)

    # --- THE INTERACTIVE SLIDER SETUP ---
    # Create an axes for the slider
    ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03], facecolor='lightgoldenrodyellow')
    
    # Create the slider (ranging from Epoch 1 to max epoch - 10)
    max_epoch = int(df['Epoch'].max())
    slider = Slider(
        ax=ax_slider,
        label='Start Epoch',
        valmin=1,
        valmax=max_epoch - 10, # Don't let them slide all the way to the end
        valinit=1,
        valstep=1,
        color='#5c5c5c'
    )

    # Define what happens when the slider moves
    def update(val):
        start_epoch = int(slider.val)
        
        # Filter the data to only look at what the slider allows
        mask = df['Epoch'] >= start_epoch
        filtered_df = df[mask]
        
        if len(filtered_df) == 0:
            return
            
        # Update X-axis limits
        for ax in [ax1, ax2, ax3]:
            ax.set_xlim(start_epoch, max_epoch)
            
        # Helper function to dynamically calculate new Y-axis boundaries with a 5% padding
        def get_padded_limits(series):
            min_val, max_val = series.min(), series.max()
            padding = (max_val - min_val) * 0.05
            if padding == 0: padding = 0.001 # Prevent crash if line is perfectly flat
            return min_val - padding, max_val + padding

        # Recalculate and apply the new Y-axis limits based ONLY on the visible data
        ax1.set_ylim(*get_padded_limits(filtered_df['Total_Loss']))
        ax2.set_ylim(*get_padded_limits(filtered_df['Recon_Loss']))
        ax3.set_ylim(*get_padded_limits(filtered_df['KL_Loss']))
        
        # Redraw the canvas
        fig.canvas.draw_idle()

    # Link the slider movement to the update function
    slider.on_changed(update)

    print("✅ Interactive graph launched! Use the slider at the bottom to crop out the early epochs.")
    # Show the window (this will block the terminal until you close the graph)
    plt.show()

if __name__ == "__main__":
    plot_metrics_interactive()