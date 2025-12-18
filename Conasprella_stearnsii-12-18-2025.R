
#with thresh-hold
# after cross validation dp = 3 and nmax = 6, rerun the SDM prediction with those rasters
##Exclude 2009-only project data
##removed correlated varaibles 



# ========= PACKAGES =========

# === Load main R packages for data prep, modeling, and evaluation ===
# readr, dplyr, tidyr → data loading and cleaning
# recipes → preprocessing steps for modeling
# workflows → combine recipe + model into one workflow
# parsnip → define and train models (like XGBoost)
# dials, tune → parameter tuning and grid search
# yardstick → performance metrics (AUC, accuracy, etc.)
# rsample → data splitting and cross-validation
# themis → handle class imbalance (oversampling)
# parallel → speed up tuning with multiple cores
# tidymodels → loads the full modeling framework conveniently


# 0) PACKAGES AND SEED
#############################

library(readr)
library(dplyr)
library(tidyr)
library(recipes)
library(workflows)
library(parsnip)
library(dials)
library(tune)
library(yardstick)
library(rsample)
library(themis)
library(parallel)
library(tidymodels)
library(sf)
library(ggplot2)
library(vip)

set.seed(1876)


#############################
# 1) LOAD DATA AND BASIC CLEANING
#############################

DATA <- readr::read_csv(
  "Conasprella_stearnsii_1995-2023_oysterD_no2009.csv",
  na = c("NULL", "", "NA")
)

# fresh source_id
DATA <- DATA %>%
  select(-any_of("source_id")) %>%
  tibble::rowid_to_column("source_id")

# exclude 2009
DATA <- DATA %>% filter(as.numeric(Year) != 2009)

# Create presence absence variable (1 = presence, 0 = absence)
DATA <- DATA %>%
  mutate(cone_pa = ifelse(Conasprella.stearnsii > 0, 1, 0))

# treat G1_SAV1 as categorical
if ("G1_SAV1" %in% names(DATA)) {
  DATA$G1_SAV1 <- as.character(DATA$G1_SAV1)
}

# overwrite clean file
readr::write_csv(DATA, "Conasprella_stearnsii_1995-2023_oysterD_no2009.csv")


#############################
# STUDY AREA (FINAL VERSION)
#A concave hull method was used to outline the points, then the polygon was
#smoothed and buffered to form the final study area.
#############################

library(sf)
library(concaveman)
library(smoothr)
library(readr)
library(dplyr)

# 1. Read points
DATA <- read_csv("Conasprella_stearnsii_1995-2023_oysterD_no2009.csv")

pts_sf <- DATA %>%
  filter(!is.na(Longitude), !is.na(Latitude)) %>%
  st_as_sf(coords = c("Longitude", "Latitude"), crs = 4326)

# 2. Extract coordinates
coords <- st_coordinates(pts_sf)

# 3. Concave hull
poly_raw <- concaveman(coords, concavity = 2)
poly_sf  <- st_polygon(list(poly_raw)) |> st_sfc(crs = 4326)

# 4. Smooth polygon
poly_smooth <- smooth(poly_sf, method = "ksmooth", smoothness = 8)

# 5. Buffer (UTM for distance)
poly_utm <- st_transform(poly_smooth, 32617)
poly_buffered <- st_buffer(poly_utm, dist = 3000)     # 3 km buffer

# 6. Back to lat lon
study_area <- st_transform(poly_buffered, 4326)

# 7. (Optional) Plot
plot(study_area, border = "red", col = NA, lwd = 2)
plot(pts_sf, add = TRUE, col = "blue", pch = 19, cex = 0.4)




#############################
# 2) CLASSIFICATION: OVERSAMPLE AND SPLIT
# Create a balanced presence–absence dataset by oversampling presences, 
#then do a grouped 75/25 train–test split by source_id

#############################

DF_BASE <- DATA %>%
  dplyr::select(-Conasprella.stearnsii, -Latitude, -Longitude)

# oversample presences
presence_idx <- which(DF_BASE$cone_pa == 1)
pos_n <- sum(DF_BASE$cone_pa == 1)
neg_n <- sum(DF_BASE$cone_pa == 0)
add_n <- max(neg_n - pos_n, 0)

oversample_idx <- if (add_n > 0) {
  sample(presence_idx, size = add_n, replace = TRUE)
} else integer(0)

DF_OS <- dplyr::bind_rows(
  DF_BASE,
  DF_BASE %>% dplyr::slice(oversample_idx)
)

cat("Class balance after oversampling:\n")
print(table(DF_OS$cone_pa))

# grouped split
stopifnot("source_id" %in% names(DF_OS))
DF_OS$cone_pa <- factor(DF_OS$cone_pa, levels = c(1, 0))

SPL <- rsample::group_initial_split(
  DF_OS,
  prop  = 0.75,
  group = source_id,
  strata = cone_pa
)

TRN <- training(SPL)
TST <- testing(SPL)


#############################
# 3) CLASSIFICATION RECIPE
# Prepare predictors for classification (remove IDs, fix missing values, encode categorical variables) 
#and create a clean matrix for tuning
#############################

rec_cls <- recipe(cone_pa ~ ., data = TRN) %>%
  step_rm(any_of(c(
    "source_id",
    "Year",
    "Latitude",
    "Longitude",
    "Conasprella.stearnsii"
  ))) %>%
  step_zv(all_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

# for tuning, get predictor matrix
prep_tmp <- prep(rec_cls)
pred_mat <- bake(prep_tmp, new_data = NULL) %>%
  dplyr::select(-cone_pa)


#############################
# 4) XGBOOST CLASSIFICATION MODEL AND TUNING
# Define an XGBoost classification model, create a tuning grid,
#run grouped cross validation,and select the best hyperparameters
#############################

xgb_spec_cls <- parsnip::boost_tree(
  trees = tune(), tree_depth = tune(), min_n = tune(),
  loss_reduction = tune(), mtry = tune(),
  sample_size = 0.8, learn_rate = 0.10
) %>%
  set_engine(
    "xgboost",
    eval_metric = "logloss",
    nthread = max(1, parallel::detectCores() - 1)
  ) %>%
  set_mode("classification")

xgb_grid_cls <- dials::grid_latin_hypercube(
  dials::trees(range = c(200, 600)),
  dials::tree_depth(range = c(2, 6)),
  dials::min_n(),
  dials::loss_reduction(),
  dials::finalize(dials::mtry(), pred_mat),
  size = 8
)

wf_cls <- workflow() %>%
  add_recipe(rec_cls) %>%
  add_model(xgb_spec_cls)

folds <- rsample::group_vfold_cv(
  TRN,
  group = source_id,
  v = 3,
  strata = cone_pa
)

tune_res <- tune::tune_grid(
  wf_cls,
  resamples = folds,
  grid      = xgb_grid_cls,
  control   = tune::control_grid(save_pred = FALSE, verbose = TRUE),
  metrics   = yardstick::metric_set(
    yardstick::roc_auc,
    yardstick::pr_auc,
    yardstick::accuracy
  )
)

best_params <- tune::select_best(tune_res, metric = "roc_auc")
print(best_params)


#############################
# 5) FINAL CLASSIFICATION FIT AND EVAL
# Fit the final XGBoost classifier, evaluate its performance on the test set, 
#visualize results, and save the model and predictions
#############################

final_wf <- tune::finalize_workflow(wf_cls, best_params)
fit_cls  <- parsnip::fit(final_wf, data = TRN)

pred_prob <- predict(fit_cls, TST, type = "prob")
pred_cls  <- predict(fit_cls, TST, type = "class")

eval_tbl <- dplyr::bind_cols(
  TST %>% dplyr::select(cone_pa),
  pred_prob,
  pred_cls
)

cat("\n=== TEST METRICS (classification) ===\n")
print(yardstick::roc_auc(eval_tbl, truth = cone_pa, .pred_1, event_level = "first"))
print(yardstick::pr_auc(eval_tbl,  truth = cone_pa, .pred_1, event_level = "first"))
print(yardstick::accuracy(eval_tbl, truth = cone_pa, .pred_class))
print(yardstick::conf_mat(eval_tbl, truth = cone_pa, estimate = .pred_class))

# confusion matrix heatmap
cm_cls <- yardstick::conf_mat(eval_tbl, truth = cone_pa, estimate = .pred_class)
cm_df  <- as.data.frame(cm_cls$table)
names(cm_df) <- c("truth", "prediction", "n")

ggplot(cm_df, aes(x = prediction, y = truth, fill = n)) +
  geom_tile() +
  geom_text(aes(label = n)) +
  labs(
    title = "Confusion Matrix (test)",
    x = "Predicted",
    y = "Truth",
    fill = "Count"
  ) +
  theme_minimal()

# variable importance
xgb_parsnip <- workflows::extract_fit_parsnip(fit_cls)
vip::vip(xgb_parsnip$fit, num_features = 20) +
  labs(title = "Top 20 variable importance (XGBoost classification)")

# save classification artifacts
saveRDS(fit_cls, file = "xgb_cls_final.rds")
readr::write_csv(
  dplyr::bind_cols(TST, pred_prob, pred_cls),
  "xgb_cls_test_predictions.csv"
)
cat("\nSaved: xgb_cls_final.rds, xgb_cls_test_predictions.csv\n")

# ROC and PR curves
roc_curve(eval_tbl, truth = cone_pa, .pred_1, event_level = "first") %>%
  autoplot() + labs(title = "ROC curve (XGBoost classification)")

pr_curve(eval_tbl, truth = cone_pa, .pred_1, event_level = "first") %>%
  autoplot() + labs(title = "Precision recall curve (XGBoost classification)")


#############################
# 6) REGRESSION MODEL (OPTIONAL BUT KEPT)
#############################

DF_REG <- DATA %>%
  dplyr::select(-cone_pa, -Latitude, -Longitude)

DF_REG$Conasprella.stearnsii <- suppressWarnings(
  as.numeric(DF_REG$Conasprella.stearnsii)
)

DF_REG <- DF_REG %>%
  dplyr::mutate(key = paste0(source_id, "__", Year))

train_keys <- sample(
  unique(DF_REG$key),
  size = floor(0.75 * dplyr::n_distinct(DF_REG$key))
)

TRN_REG <- DF_REG %>% dplyr::filter(key %in% train_keys)
TST_REG <- DF_REG %>% dplyr::filter(!key %in% train_keys)

cat("TRN_REG rows:", nrow(TRN_REG), " TST_REG rows:", nrow(TST_REG), "\n")

rec_reg <- recipe(Conasprella.stearnsii ~ ., data = TRN_REG) %>%
  step_rm(any_of(c("source_id", "Year", "key"))) %>%
  step_zv(all_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

prep_tmp_reg <- prep(rec_reg)
pred_mat_reg <- bake(prep_tmp_reg, new_data = NULL) %>%
  dplyr::select(-Conasprella.stearnsii)

xgb_spec_reg <- parsnip::boost_tree(
  trees = tune(), tree_depth = tune(), min_n = tune(),
  loss_reduction = tune(), mtry = tune(),
  sample_size = 0.8, learn_rate = 0.10
) %>%
  set_engine(
    "xgboost",
    eval_metric = "rmse",
    nthread = max(1, parallel::detectCores() - 1)
  ) %>%
  set_mode("regression")

xgb_grid_reg <- dials::grid_latin_hypercube(
  dials::trees(range = c(300, 2000)),
  dials::tree_depth(range = c(2, 8)),
  dials::min_n(),
  dials::loss_reduction(),
  dials::finalize(dials::mtry(), pred_mat_reg),
  size = 12
)

wf_reg <- workflow() %>%
  add_recipe(rec_reg) %>%
  add_model(xgb_spec_reg)

folds_reg <- rsample::vfold_cv(TRN_REG, v = 3)

tune_res_reg <- tune::tune_grid(
  wf_reg,
  resamples = folds_reg,
  grid      = xgb_grid_reg,
  control   = tune::control_grid(save_pred = FALSE, verbose = TRUE),
  metrics   = yardstick::metric_set(
    yardstick::rmse,
    yardstick::mae,
    yardstick::rsq
  )
)

best_params_reg <- tune::select_best(tune_res_reg, metric = "rmse")
print(best_params_reg)

final_wf_reg <- tune::finalize_workflow(wf_reg, best_params_reg)
fit_reg <- parsnip::fit(final_wf_reg, data = TRN_REG)

pred_reg <- predict(fit_reg, TST_REG) %>%
  dplyr::bind_cols(TST_REG %>% dplyr::select(Conasprella.stearnsii))

names(pred_reg) <- c(".pred", "truth")

cat("\n=== TEST METRICS (regression) ===\n")
print(yardstick::rmse(pred_reg, truth = truth, estimate = .pred))
print(yardstick::mae(pred_reg,  truth = truth, estimate = .pred))
print(yardstick::rsq(pred_reg,  truth = truth, estimate = .pred))

saveRDS(fit_reg, "xgb_reg_final.rds")
readr::write_csv(
  dplyr::bind_cols(TST_REG, .pred = pred_reg$.pred),
  "xgb_reg_test_predictions.csv"
)
cat("\nSaved: xgb_reg_final.rds, xgb_reg_test_predictions.csv\n")



#############################
# 8) PREDICTOR RASTER STACK (IDW)
#############################

library(terra)
library(gstat)
library(sp)

DATA_grid <- readr::read_csv(
  "Conasprella_stearnsii_1995-2023_oysterD_no2009.csv",
  na = c("NULL", "", "NA")
) %>%
  data.frame()


# drop target and coords and id like in classification
drops <- c(
  "Conasprella.stearnsii",
  "cone_pa",
  "Latitude",
  "Longitude",
  "source_id",
  "Year",
  "StationNumber"
)

preds <- DATA_grid %>%
  dplyr::select(-any_of(drops))

# numeric predictors only (G1_SAV1 will be added later by nearest neighbor)
num_vars <- names(preds)[sapply(preds, is.numeric)]

# project study area and points to UTM
study_area_utm <- st_transform(study_area, 32617)   # do this ONCE after you build study_area

sa_m <- study_area_utm

tmpl <- rast(
  ext(vect(study_area_utm)),
  resolution = 50,
  crs = crs(vect(study_area_utm))
)



# IDW helper
pts_m <- st_as_sf(
  DATA_grid,
  coords = c("Longitude", "Latitude"),
  crs = 4326
) %>% 
  st_transform(32617)


idw_raster <- function(var, pts, tmpl, sa_m, DATA_grid){
  
  ok <- is.finite(DATA_grid[[var]])
  if (sum(ok) < 3) return(NULL)
  
  sp_pts <- try(as(pts[ok, ], "Spatial"), silent = TRUE)
  if (inherits(sp_pts, "try-error")) return(NULL)
  
  sp_pts$val <- DATA_grid[[var]][ok]
  
  gs <- gstat::gstat(
    formula = val ~ 1,
    data = sp_pts,
    nmax = 6,
    set = list(idp = 3)
    
  )
  
  grd_xy <- terra::xyFromCell(tmpl, 1:terra::ncell(tmpl))
  grd_df <- data.frame(x = grd_xy[,1], y = grd_xy[,2])
  
  coordinates(grd_df) <- ~ x + y
  gridded(grd_df) <- TRUE
  
  proj4string(grd_df) <- proj4string(sp_pts)
  
  pred <- try(predict(gs, grd_df), silent = TRUE)
  if (inherits(pred, "try-error")) return(NULL)
  
  out <- try(rast(pred["var1.pred"]), silent = TRUE)
  if (inherits(out, "try-error")) return(NULL)
  
  names(out) <- var
  return(out)
}



test <- idw_raster(num_vars[1], pts_m, tmpl, sa_m, DATA_grid)
class(test)



##this takes time

rast_list <- lapply(num_vars, idw_raster,
                    pts = pts_m,
                    tmpl = tmpl,
                    sa_m = study_area_utm,
                    DATA_grid = DATA_grid)

rast_list <- rast_list[!sapply(rast_list, is.null)]

pred_stack <- rast(rast_list)
pred_stack <- terra::mask(pred_stack, vect(study_area_utm))


writeRaster(pred_stack, "predictor_stack.tif", overwrite = TRUE)

print(pred_stack)
names(pred_stack)
plot(pred_stack[[1]])
plot(vect(sa_m), add = TRUE, col = NA, lwd = 2)


pred_df <- as.data.frame(pred_stack, xy = TRUE, na.rm = TRUE)
saveRDS(pred_df, "predictor_grid_df.rds")


#check

plot(pred_stack[[1]], main="Check raster continuity")

summary(values(pred_stack[[1]]))

#############################
# 9) GRID DATAFRAME FROM RASTER
#############################

pred_stack <- pred_stack     # use the one you already created


pred_df <- as.data.frame(pred_stack, xy = TRUE, na.rm = TRUE)
glimpse(pred_df)

saveRDS(pred_df, "predictor_grid_df.rds")


#############################
# 10) ADD G1_SAV1 BY NEAREST NEIGHBOR
#############################

pred_df <- readRDS("predictor_grid_df.rds")

# categorical source
cats <- DATA_grid[, c("Longitude", "Latitude", "G1_SAV1")]
cats <- cats[!is.na(cats$G1_SAV1), ]
cats$G1_SAV1 <- as.character(cats$G1_SAV1)

pts_cat <- st_as_sf(
  cats,
  coords = c("Longitude", "Latitude"),
  crs = 4326
) %>%
  st_transform(32617)

grid_sf <- st_as_sf(pred_df, coords = c("x", "y"), crs = 32617)

nn <- st_nearest_feature(grid_sf, pts_cat)
pred_cats <- st_drop_geometry(pts_cat[nn, "G1_SAV1"])

pred_full <- cbind(
  x = st_coordinates(grid_sf)[, 1],
  y = st_coordinates(grid_sf)[, 2],
  pred_df[, !(names(pred_df) %in% c("x", "y"))],
  G1_SAV1 = pred_cats$G1_SAV1
)

pred_full$G1_SAV1[is.na(pred_full$G1_SAV1)] <- "Unknown"
pred_full$G1_SAV1 <- as.character(pred_full$G1_SAV1)

saveRDS(pred_full, "predictor_grid_with_cats.rds")
head(pred_full)


#############################
# 11) PREDICT PROBABILITIES ON GRID
#############################

pred_full <- readRDS("predictor_grid_with_cats.rds")

coords <- pred_full[, c("x", "y")]
X <- pred_full[, setdiff(names(pred_full), c("x", "y", "geometry"))]

# G1_SAV1 must be character; recipe will string2factor and dummy
if ("G1_SAV1" %in% names(X)) {
  X$G1_SAV1 <- as.character(X$G1_SAV1)
}

# load trained classification workflow
fit_cls <- readRDS("xgb_cls_final.rds")

X$source_id <- 1:nrow(X)
X$Year <- 9999

pred_probs <- predict(fit_cls, new_data = X, type = "prob")

pred_out <- cbind(coords, pred_probs)
saveRDS(pred_out, "xgb_prob_grid.rds")
head(pred_out)

# raster in UTM
r_prob <- rast(pred_out[, c("x", "y", ".pred_1")],
               type = "xyz",
               crs  = "EPSG:32617")

writeRaster(r_prob, "xgb_prob_map.tif", overwrite = TRUE)


#############################
# 12) FINAL MAP WITH COASTLINE
#############################

library(rnaturalearth)
library(rnaturalearthdata)
library(ggspatial)

r_prob <- rast("xgb_prob_map.tif")

# reproject to WGS84
r_prob_wgs <- terra::project(r_prob, "EPSG:4326", method = "bilinear")
names(r_prob_wgs) <- "prob_presence"

# detailed Florida outline from your shapefile folder
fl_outline <- st_read("Detailed_Florida_State_Boundary.shp") %>%
  st_make_valid() %>%
  st_transform(4326)



##### Probability of occurrence

library(rnaturalearth)
library(rnaturalearthdata)
library(ggspatial)

r_prob <- rast("xgb_prob_map.tif")

# reproject to WGS84
r_prob_wgs <- terra::project(r_prob, "EPSG:4326", method = "bilinear")
names(r_prob_wgs) <- "prob_presence"

# Florida outline
fl_outline <- st_read("Detailed_Florida_State_Boundary.shp") %>%
  st_make_valid() %>%
  st_transform(4326)

# ***** LAND MASK *****
r_prob_wgs <- mask(r_prob_wgs, vect(fl_outline), inverse = TRUE)

# water background
par(bg = "lightblue")

plot(
  r_prob_wgs,
  main = "Probability of occurrence (idp=3 nmax=6)",
  col = colorRampPalette(c("#f0f7e8","lightgreen","yellow","orange","red"))(100),
  colNA = NA         # NA transparent so water shows blue
)

# land fill (gray)
plot(st_geometry(fl_outline), add = TRUE, col = "gray70", border = NA)

# coastline outline (not blue)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 0.8)



##### Probability of occurrence map WITH PRESENCE POINTS

library(rnaturalearth)
library(rnaturalearthdata)
library(ggspatial)

r_prob <- rast("xgb_prob_map.tif")

# reproject to WGS84
r_prob_wgs <- terra::project(r_prob, "EPSG:4326", method = "bilinear")
names(r_prob_wgs) <- "prob_presence"

# Florida outline
fl_outline <- st_read("Detailed_Florida_State_Boundary.shp") %>%
  st_make_valid() %>%
  st_transform(4326)

# ***** LAND MASK *****
r_prob_wgs <- mask(r_prob_wgs, vect(fl_outline), inverse = TRUE)

# water background
par(bg = "lightblue")

plot(
  r_prob_wgs,
  main = "Probability of occurrence (idp=3 nmax=6)",
  col = colorRampPalette(c("#f0f7e8","lightgreen","yellow","orange","red"))(100),
  colNA = NA         # NA transparent so water shows blue
)

# land fill (gray)
plot(st_geometry(fl_outline), add = TRUE, col = "gray70", border = NA)

# coastline outline (not blue)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 0.8)

# ***** REAL PRESENCE POINTS *****
pres <- DATA %>% filter(Conasprella.stearnsii > 0)

pres_sf <- st_as_sf(
  pres,
  coords = c("Longitude", "Latitude"),
  crs = 4326
)

coords <- st_coordinates(pres_sf)

# plot presence points
# plot presence points (high contrast with outline)
points(coords[,1], coords[,2], pch = 16, col = "#7B2CBF", cex = 0.7)
points(coords[,1], coords[,2], pch = 1,  col = "black", cex = 0.7, lwd = 0.8)



##### Presence–absence map (binary raster) + simple basemap + presence points

library(terra)
library(sf)
library(dplyr)
library(readr)

# 1) read binary presence–absence raster (0/1)
r_pa <- rast("xgb_presence_absence_thr_0.096.tif")
r_pa_wgs <- terra::project(r_pa, "EPSG:4326", method = "near")

# 2) Florida outline (basemap)
fl_outline <- st_read("Detailed_Florida_State_Boundary.shp") %>%
  st_make_valid() %>%
  st_transform(4326)

# mask land (keep water only)
r_pa_wgs <- terra::mask(r_pa_wgs, terra::vect(fl_outline), inverse = TRUE)

# 3) presence points from your CSV (cone_pa == 1)
DATA <- readr::read_csv("Conasprella_stearnsii_1995-2023_oysterD_no2009.csv", na = c("NULL","","NA"))
pres_sf <- DATA %>%
  filter(cone_pa == 1, !is.na(Longitude), !is.na(Latitude)) %>%
  st_as_sf(coords = c("Longitude", "Latitude"), crs = 4326)

# 4) plot
par(bg = "lightblue")  # water background

plot(
  r_pa_wgs,
  col = c("gray70", "red"),  # 0=absence, 1=presence
  legend = FALSE,
  axes = TRUE,
  main = "Presence–absence map (threshold = 0.096)"
)

# coastline
plot(st_geometry(fl_outline), add = TRUE, border = "turquoise3", lwd = 0.8)

# presence points (observed)
plot(st_geometry(pres_sf), add = TRUE, pch = 20, cex = 0.6)

# legend (no 0/1)
legend(
  "topright",
  legend = c("Absence", "Presence", "Observed presence points"),
  fill   = c("gray70", "red", NA),
  border = c(NA, NA, NA),
  pch    = c(NA, NA, 20),
  pt.cex = c(NA, NA, 0.9),
  bty    = "n"
)


#####################threshold

# TSS threshold = threshold that maximizes sensitivity + specificity
# eval_tbl already has: truth cone_pa and prob column .pred_1

thr_grid <- seq(0, 1, by = 0.001)


tss_tbl <- dplyr::bind_rows(lapply(thr_grid, function(thr) {
  pred_bin <- factor(ifelse(eval_tbl$.pred_1 >= thr, 1, 0), levels = c(1, 0))
  tmp <- dplyr::tibble(truth = eval_tbl$cone_pa, estimate = pred_bin)
  
  dplyr::tibble(
    thr = thr,
    sens = yardstick::sens(tmp, truth = truth, estimate = estimate, event_level = "first")$.estimate,
    spec = yardstick::spec(tmp, truth = truth, estimate = estimate, event_level = "first")$.estimate,
    tss  = sens + spec
  )
}))

best_thr_tss <- tss_tbl$thr[which.max(tss_tbl$tss)]
best_thr_tss



# SES threshold selection (Sensitivity = Specificity)

ses_tbl <- dplyr::bind_rows(lapply(thr_grid, function(thr) {
  pred_bin <- factor(ifelse(eval_tbl$.pred_1 >= thr, 1, 0), levels = c(1, 0))
  tmp <- dplyr::tibble(truth = eval_tbl$cone_pa, estimate = pred_bin)
  
  sens <- yardstick::sens(tmp, truth = truth, estimate = estimate, event_level = "first")$.estimate
  spec <- yardstick::spec(tmp, truth = truth, estimate = estimate, event_level = "first")$.estimate
  
  dplyr::tibble(
    thr = thr,
    sens = sens,
    spec = spec,
    diff = abs(sens - spec)
  )
}))

best_thr_ses <- ses_tbl$thr[which.min(ses_tbl$diff)]
best_thr_ses



# ===========================
# Thresholded presence–absence map (TSS / SES = 0.096)
# ===========================

thr_val <- 0.096

# 1) binary raster (0 = absence, 1 = presence)
r_bin_wgs <- r_prob_wgs >= thr_val
r_bin_wgs <- terra::ifel(r_bin_wgs, 1, 0)
names(r_bin_wgs) <- "presence_absence"

# 2) mask land (ocean only)
r_bin_wgs <- terra::mask(r_bin_wgs, terra::vect(fl_outline), inverse = TRUE)

# 3) convert to categorical and set labels
r_bin_wgs <- as.factor(r_bin_wgs)
levels(r_bin_wgs) <- data.frame(
  value = c(0, 1),
  label = c("Absence", "Presence")
)

# 4) save raster
terra::writeRaster(
  r_bin_wgs,
  "xgb_presence_absence_thr_0.096.tif",
  overwrite = TRUE
)

# 5) plot with correct colors and legend
# water background
par(bg = "lightblue")

# plot binary raster
plot(
  r_bin_wgs,
  col  = c("#FCE8D5", "#5A189A"),   # Absence, Presence
  axes = TRUE,
  main = "Presence-absence map (threshold = 0.096)"
)

# land fill (gray)
plot(st_geometry(fl_outline), add = TRUE, col = "gray70", border = NA)

# coastline (black)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 0.8)












