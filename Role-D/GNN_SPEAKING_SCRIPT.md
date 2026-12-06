# Speaking script: graph neural network slides (about 1 min each)

## Slide 1: An LSTM per county, then the counties talk

The professor suggested starting with a GNN and an RNN together, so that is what we built.

**Step 1.** Each county's last 72 hours, eight weather variables, go through an LSTM. We add its static fields and the time of day and year. That gives one vector per county, z_i.

**Step 2.** The counties then exchange information over a graph. Each county takes a weighted sum of its neighbours' vectors, with weights from a matrix A, and adds it to its own. We do this twice. Two layers is deliberate: deeper GCNs oversmooth, and neighbouring counties end up with the same forecast.

**Step 3.** The same hurdle head as every other model gives the probability of rain and the expected amount.

**The maps.** Only A changes between the models. These are the real weights for Bibb County during the January 2022 storm:
- **No graph:** A is the identity, so the county hears only itself. This is our control.
- **Distance GCN:** Gaussian weights out to 100 km, the same in every direction.
- **Wind GCN:** only counties upwind of Bibb, rebuilt every hour from the wind.
- **GAT:** the model learns the weights itself, separately for every hour.

Look at the last two. The surface wind came from the east, so the wind graph looks east. The GAT learned to look west, which is where the storm was actually coming from.

## Slide 2: Attention helps most, the wind graph least

Every point compares a graph with the identical network without one, on the 2022 test year, 3 seeds each.

**Every graph helps, and learned attention helps most.** GAT improves the Brier score by almost 12% at 1 to 3 hours and 8% at 6 hours. The distance graph gets about half that.

**The gain fades with lead time.** By 24 hours it is 1.5 to 2.4%. That is the same pattern as every other model family.

**The wind graph is the weakest.** It never beats plain distance, and at 12 and 24 hours it is not significant. The upwind LightGBM and the wind-aware transformer showed the same thing. Surface wind is not the direction storms move.

**On the right, the actual scores at 6 hours.** GAT's Brier is 0.0594, which ties the boosted trees, our best model so far. Its RMSE of 1.62 mm is the lowest number of all our models.

## Likely questions

- **Is GAT's RMSE significantly better than the others?**
  - Against the boosted trees, yes: 1.62 vs 1.68 mm, p = 0.005. Against LightGBM, also yes.
  - Against the transformer, no: 1.62 vs 1.66, p = 0.13, and the transformer has only one seed. So say "lowest", not "significantly best".
- **Why does the wind graph fail?**
  - It uses the 10 m wind at the forecast hour. Storms move with the winds higher up, and near a front the surface wind can point the opposite way, as in the January storm.
  - It also throws away crosswind and downwind neighbours, which the distance graph keeps.
- **Is this a fair comparison?**
  - Every variant uses the same LSTM, layers, loss and training budget.
  - The settings were fixed before testing and borrowed from the team's transformer, not tuned per model.
  - The control is the same network with A = I. GAT has about 9 k extra parameters for its attention scores (79 k vs 70 k).
- **Training cost?**
  - About 1 second per epoch on an RTX 5090, under a minute per model.
  - We used early stopping on the 2021 validation weeks and ran the 2022 test once.
- **Counties never seen in training?**
  - All four variants are 7–10% worse on Brier, the no-graph control included.
  - The neural network extrapolates poorly in latitude for a whole held-out band. The trees lose only 0–3%.
  - GAT is still the best of the four on those counties.
- **Why is the distance GCN slightly above GAT at 24 h?**
  - 2.4% vs 1.5%, but the difference between them is not significant (p = 0.22).
- **Is the "GAT looks west" claim general?**
  - No. It is one storm and one county, shown as an illustration. We did not test it across all hours.
