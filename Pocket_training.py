import numpy as np
import matplotlib.pyplot as plt
import os

from linear_classifier import ( 
    eout,
    load_csv_training_data,
    pocket,
    standardize,
    target_mapping,  
    load_sample_data,
    eda_summary
)

rng = np.random.default_rng(42) 

#Load sample dataset, comment this out if you want to use your own dataset
X, y, feature_names, total = load_sample_data()

#To Use CSV file, uncomment below lines 
#X, y, feature_names, total = load_csv_training_data("training data path")  # Provide your CSV file path here   


#Default training N_values for Breast Cancer Dataset, comment this out for larger datasets
N_values = [30, 60, 100, 150, 200, 260, 320, 380, 440, 500]

#uncomment this to use with larger datasets.
#uncomment which ever range you want to use based on dataset size
#N_values = np.concatenate([
    #np.arange(30, 500, 50),      # finer steps early, uncomment for small dataset
    #np.arange(500, 5000, 500),   # medium steps, uncomment for medium dataset
    #np.arange(5000, 50001, 5000) # coarse steps, uncomment for large dataset
#])

#Uncomment this to run EDA summary
#eda_summary(X, y, feature_names)

#Fixed permutation of indices
idx=rng.permutation(total)
# Safety: remove any N larger than dataset size
N_values = [n for n in N_values if n < total]

best_w, best_mean, best_std, N_star = None, None, None, None
optimal = False

#To Collect Ein and Eout for plotting later
Ein_list, Eout_list,N_list = [], [], []



print(" N  |  Ein   Eout   updates")

#Training
for N in N_values:
    # Pick N random samples for training
    n = idx[:N]
    m = np.ones(total, dtype=bool)
    m[n] = False

    Xn, mean, std = standardize(X[n], return_params=True)
    yn = target_mapping(y[n]) #Comment this out if Y is already in -1, 1 format
    Xm = standardize(X[m], mean=mean, std=std)
    ym = target_mapping(y[m]) #Comment this out if Y is already in -1, 1 format

    w, Ein, Updates = pocket(Xn, yn, max_epochs=1000)
    Eout = eout(Xm, ym, w)
    print(f"{N:3d} | {Ein:.3f}  {Eout:.3f}   {Updates}")

    #Collect for plotting later
    Ein_list.append(Ein)
    Eout_list.append(Eout)
    N_list.append(N)
   
    #Check Error tolerance 
    #You can adjust these values as needed
    gap = abs(Eout - Ein)
    ein_base = 0.006 

    if Ein <= max(1/N, ein_base) and gap <= 0.02:
        best_w = w
        best_mean = mean
        best_std = std
        best_Ein = Ein
        best_Eout = Eout
        best_gap = gap
        best_updates = Updates
        N_star = N 
        optimal = True
        break 
    else :
        best_w = w
        best_mean = mean
        best_std = std
        best_Ein = Ein
        best_Eout = Eout
        best_gap = gap
        best_updates = Updates

if optimal:
    print(f"\n Generalization achieved at N = {N_star}, learning has happened.")
else:
    print("\nModel did not generalize within given N values, consider increasing N range.") 

#Saved Artifacts
if best_w is None:
    raise RuntimeError("No best_w found. Check N_values or training loop.")
art_path = os.path.join(os.path.dirname(__file__), "pocket_artifacts.npz")
np.savez(
    art_path,
    best_w=best_w,
    best_mean=best_mean,
    best_std=best_std,
    feature_names=np.array(feature_names, dtype=object),
    best_Ein=best_Ein,
    best_Eout=best_Eout,
    best_gap=best_gap,
    best_updates=best_updates,
    N_star=(N_star if optimal else None),
)

print(f"Artifacts saved to {art_path}")

#Plotting 
plt.figure(figsize=(8,5))
plt.plot(N_list, Ein_list, marker = 'o', markersize=3, color ='blue', label='Ein')
plt.plot(N_list, Eout_list, marker = 'o', markersize=3, color = 'red', label='Eout')
plt.xlabel('Number of Training Samples (N)')
plt.ylabel('Error')
plt.title('Pocket algorithm parameters')
plt.legend()
plt.grid(True)
save_path = os.path.join(os.path.dirname(__file__), 'PocketPerformanceFig.pdf')
plt.savefig(save_path)
print(f"Plot saved as {save_path}")
print('Saved model parameters.pdf')
#plt.show()  #Uncomment this line if you want to see the plot immediately

