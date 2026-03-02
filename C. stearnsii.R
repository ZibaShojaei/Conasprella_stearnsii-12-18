# 0) Libraries
# =========================
library(readr)
library(dplyr)
library(sf)
library(concaveman)
library(smoothr)
library(tidymodels)
library(terra)
library(gstat)
library(sp)   
library(tibble)

set.seed(1876)

# =========================
# 1) User settings
# =========================
csv_path <- "Conasprella_stearnsii_1995-2023.csv"

modern_start_year <- 2010
modern_end_year   <- 2023

idw_resolution_m <- 50
idw_nmax <- 6
idw_idp  <- 3

utm_epsg <- 32617
wgs_epsg <- 4326

# optional coastline shapefile for masking land
fl_shp_path <- "Detailed_Florida_State_Boundary.shp"

# output names
out_model_rds <- "xgb_cls_fulltrain.rds"
out_pred_stack_modern_tif <- "predictor_stack_modern_2010-2023_mean.tif"
out_pred_grid_modern_rds  <- "predictor_grid_modern_2010-2023_mean.rds"
out_prob_raster_tif <- "xgb_prob_map_modern_2010-2023_mean.tif"

# =========================
# 2) Load and clean full data
# =========================
DATA <- readr::read_csv(csv_path, na = c("NULL", "", "NA"))

# keep your old pattern, but ALSO create a stable original id for leakage control
DATA <- DATA %>%
  select(-dplyr::any_of("source_id")) %>%
  tibble::rowid_to_column("source_id") %>%
  mutate(orig_id = source_id)   # <-- IMPORTANT: stable id used ONLY for grouping

DATA <- DATA %>%
  mutate(Year = suppressWarnings(as.numeric(Year))) %>%
  filter(!is.na(Year)) %>%
  filter(Year != 2009)

DATA <- DATA %>%
  mutate(cone_pa = ifelse(Conasprella.stearnsii > 0, 1, 0))

if ("dominant_seagrass_type" %in% names(DATA)) {
  DATA$dominant_seagrass_type <- as.character(DATA$dominant_seagrass_type)
}

stopifnot(all(c("Longitude","Latitude","Year","cone_pa","source_id","orig_id") %in% names(DATA)))

# =========================
# 3) Build study area polygon (same as before)
# =========================
pts_sf <- DATA %>%
  filter(is.finite(Longitude), is.finite(Latitude)) %>%
  st_as_sf(coords = c("Longitude", "Latitude"), crs = wgs_epsg)

coords_mat <- st_coordinates(pts_sf)

poly_raw <- concaveman(coords_mat, concavity = 2)
poly_sf  <- st_polygon(list(poly_raw)) |> st_sfc(crs = wgs_epsg)

poly_smooth <- smoothr::smooth(poly_sf, method = "ksmooth", smoothness = 8)

poly_utm <- st_transform(poly_smooth, utm_epsg)
poly_buffered <- st_buffer(poly_utm, dist = 3000)

study_area <- st_transform(poly_buffered, wgs_epsg)
study_area_utm <- st_transform(study_area, utm_epsg)

# =========================
# Develop SDM using 1995–2023 data (excluding 2009);
# Oversample FIRST, but prevent duplicate leakage by grouping on orig_id
# =========================

DF_BASE <- DATA %>%
  select(-Conasprella.stearnsii, -Latitude, -Longitude)

# oversample presences to balance
presence_idx <- which(DF_BASE$cone_pa == 1)
pos_n <- sum(DF_BASE$cone_pa == 1)
neg_n <- sum(DF_BASE$cone_pa == 0)
add_n <- max(neg_n - pos_n, 0)

oversample_idx <- if (add_n > 0) sample(presence_idx, size = add_n, replace = TRUE) else integer(0)

DF_OS <- dplyr::bind_rows(
  DF_BASE,
  dplyr::slice(DF_BASE, oversample_idx)
)

DF_OS$cone_pa <- factor(DF_OS$cone_pa, levels = c(1, 0))

# grouped split (CRITICAL: group on orig_id, not source_id)
SPL <- rsample::group_initial_split(
  DF_OS,
  prop  = 0.75,
  group = orig_id,
  strata = cone_pa
)

TRN <- training(SPL)
TST <- testing(SPL)

# recipe
rec_cls <- recipe(cone_pa ~ ., data = TRN) %>%
  step_rm(dplyr::any_of(c(
    "orig_id", "source_id", "Year", "Latitude", "Longitude",
    "Conasprella.stearnsii", "StationNumber"
  ))) %>%
  step_zv(all_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

prep_tmp <- prep(rec_cls)
pred_mat <- bake(prep_tmp, new_data = NULL) %>%
  select(-cone_pa)

# xgboost model + tuning grid
xgb_spec_cls <- parsnip::boost_tree(
  trees = tune(),
  tree_depth = tune(),
  min_n = tune(),
  loss_reduction = tune(),
  mtry = tune(),
  sample_size = 0.8,
  learn_rate = 0.10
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
  size = 10
)

wf_cls <- workflow() %>%
  add_recipe(rec_cls) %>%
  add_model(xgb_spec_cls)

# grouped CV (CRITICAL: group on orig_id to keep duplicates together)
folds <- rsample::group_vfold_cv(
  TRN,
  group = orig_id,
  v = 3,
  strata = cone_pa
)

tune_res <- tune::tune_grid(
  wf_cls,
  resamples = folds,
  grid = xgb_grid_cls,
  control = tune::control_grid(save_pred = FALSE, verbose = TRUE),
  metrics = yardstick::metric_set(roc_auc, pr_auc, accuracy)
)

best_params <- tune::select_best(tune_res, metric = "roc_auc")

final_wf <- tune::finalize_workflow(wf_cls, best_params)
fit_cls  <- parsnip::fit(final_wf, data = TRN)

# quick test metrics
pred_prob <- predict(fit_cls, TST, type = "prob")
pred_cls  <- predict(fit_cls, TST, type = "class")

eval_tbl <- bind_cols(
  TST %>% select(cone_pa),
  pred_prob,
  pred_cls
)

print(yardstick::roc_auc(eval_tbl, truth = cone_pa, .pred_1, event_level = "first"))
print(yardstick::pr_auc(eval_tbl,  truth = cone_pa, .pred_1, event_level = "first"))
print(yardstick::accuracy(eval_tbl, truth = cone_pa, .pred_class))

saveRDS(fit_cls, out_model_rds)

# ===== PERFORMANCE REPORTING =====

cm_cls <- yardstick::conf_mat(eval_tbl, truth = cone_pa, estimate = .pred_class)
print(cm_cls)

cm_df <- as.data.frame(cm_cls$table)
names(cm_df) <- c("truth", "prediction", "n")

ggplot2::ggplot(cm_df, ggplot2::aes(x = prediction, y = truth, fill = n)) +
  ggplot2::geom_tile() +
  ggplot2::geom_text(ggplot2::aes(label = n)) +
  ggplot2::labs(x = "Predicted", y = "Truth", fill = "Count") +
  ggplot2::theme_minimal()

yardstick::roc_curve(eval_tbl, truth = cone_pa, .pred_1, event_level = "first") %>%
  ggplot2::autoplot()

yardstick::pr_curve(eval_tbl, truth = cone_pa, .pred_1, event_level = "first") %>%
  ggplot2::autoplot()

# REGRESSION MODEL (XGBoost)
# =========================

DF_REG <- DATA %>%
  dplyr::select(-cone_pa, -Latitude, -Longitude)

DF_REG$Conasprella.stearnsii <- suppressWarnings(as.numeric(DF_REG$Conasprella.stearnsii))

DF_REG <- DF_REG %>%
  dplyr::filter(!is.na(Conasprella.stearnsii))

# grouped split (kept as you had it; grouping is neutral here but harmless)
SPL_REG <- rsample::initial_split(
  DF_REG,
  prop = 0.75
)

TRN_REG <- rsample::training(SPL_REG)
TST_REG <- rsample::testing(SPL_REG)

cat("TRN rows:", nrow(TRN_REG), " TST rows:", nrow(TST_REG), "\n")

rec_reg <- recipe(Conasprella.stearnsii ~ ., data = TRN_REG) %>%
  step_rm(dplyr::any_of(c("orig_id","source_id","Year","StationNumber"))) %>%
  step_zv(all_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

prep_tmp <- prep(rec_reg)
pred_mat <- bake(prep_tmp, new_data = NULL) %>%
  dplyr::select(-Conasprella.stearnsii)

xgb_spec_reg <- parsnip::boost_tree(
  trees          = tune(),
  tree_depth     = tune(),
  min_n          = tune(),
  loss_reduction = tune(),
  sample_size    = tune(),
  mtry           = tune(),
  learn_rate     = tune()
) %>%
  set_engine(
    "xgboost",
    eval_metric = "rmse",
    nthread = max(1, parallel::detectCores() - 1)
  ) %>%
  set_mode("regression")

xgb_grid_reg <- dials::grid_latin_hypercube(
  dials::trees(range = c(200, 1500)),
  dials::tree_depth(range = c(2, 8)),
  dials::min_n(),
  dials::loss_reduction(),
  dials::sample_prop(),
  dials::finalize(dials::mtry(), pred_mat),
  dials::learn_rate(range = c(0.001, 0.3), trans = NULL),
  size = 25
)

wf_reg <- workflow() %>%
  add_recipe(rec_reg) %>%
  add_model(xgb_spec_reg)

folds_reg <- rsample::vfold_cv(
  TRN_REG,
  v = 3
)

tune_res_reg <- tune::tune_grid(
  wf_reg,
  resamples = folds_reg,
  grid      = xgb_grid_reg,
  control   = tune::control_grid(verbose = TRUE),
  metrics   = yardstick::metric_set(rmse, mae, rsq)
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

# =========================
# 5) Build modern predictor rasters (2010–2023)
# =========================

drops_for_predictors <- c(
  "Conasprella.stearnsii",
  "cone_pa",
  "Latitude",
  "Longitude",
  "source_id",
  "orig_id",
  "Year",
  "StationNumber"
)

tmpl <- rast(
  ext(vect(study_area_utm)),
  resolution = idw_resolution_m,
  crs = crs(vect(study_area_utm))
)

idw_raster_one <- function(df_year, var_name, pts_sf_utm, tmpl, nmax, idp) {
  ok <- is.finite(df_year[[var_name]])
  if (sum(ok) < 3) return(NULL)
  
  sp_pts <- try(as(pts_sf_utm[ok, ], "Spatial"), silent = TRUE)
  if (inherits(sp_pts, "try-error")) return(NULL)
  
  sp_pts$val <- df_year[[var_name]][ok]
  
  gs <- gstat::gstat(
    formula = val ~ 1,
    data = sp_pts,
    nmax = nmax,
    set = list(idp = idp)
  )
  
  grd_xy <- terra::xyFromCell(tmpl, 1:terra::ncell(tmpl))
  grd_df <- data.frame(x = grd_xy[,1], y = grd_xy[,2])
  sp::coordinates(grd_df) <- ~ x + y
  sp::gridded(grd_df) <- TRUE
  sp::proj4string(grd_df) <- sp::proj4string(sp_pts)
  
  pred <- try(predict(gs, grd_df), silent = TRUE)
  if (inherits(pred, "try-error")) return(NULL)
  
  out <- try(rast(pred["var1.pred"]), silent = TRUE)
  if (inherits(out, "try-error")) return(NULL)
  
  names(out) <- var_name
  return(out)
}

DATA_modern <- DATA %>%
  filter(Year >= modern_start_year, Year <= modern_end_year) %>%
  filter(is.finite(Longitude), is.finite(Latitude))

if (nrow(DATA_modern) < 50) stop("Too few modern points after filtering years and coords.")

pred_df0 <- DATA_modern %>% select(-dplyr::any_of(drops_for_predictors))
num_vars <- names(pred_df0)[sapply(pred_df0, is.numeric)]
if (length(num_vars) == 0) stop("No numeric predictors found to interpolate.")

pts_modern_utm <- st_as_sf(
  DATA_modern,
  coords = c("Longitude","Latitude"),
  crs = wgs_epsg
) %>% st_transform(utm_epsg)

years_vec <- sort(unique(DATA_modern$Year))
yearly_stacks <- list()

for (yy in years_vec) {
  df_y <- DATA_modern %>% filter(Year == yy) %>% data.frame()
  if (nrow(df_y) < 10) next
  
  pts_y <- st_as_sf(
    df_y,
    coords = c("Longitude","Latitude"),
    crs = wgs_epsg
  ) %>% st_transform(utm_epsg)
  
  rast_list <- lapply(num_vars, function(vv) {
    idw_raster_one(df_year = df_y, var_name = vv, pts_sf_utm = pts_y,
                   tmpl = tmpl, nmax = idw_nmax, idp = idw_idp)
  })
  
  rast_list <- rast_list[!sapply(rast_list, is.null)]
  if (length(rast_list) == 0) next
  
  stck <- rast(rast_list)
  stck <- mask(stck, vect(study_area_utm))
  
  yearly_stacks[[as.character(yy)]] <- stck
  message("Built yearly predictor stack for year: ", yy)
}

if (length(yearly_stacks) < 2) stop("Not enough yearly stacks built. Check years and missing data.")

common_layers <- Reduce(intersect, lapply(yearly_stacks, names))
if (length(common_layers) == 0) stop("No common predictor layers across yearly stacks.")
yearly_stacks <- lapply(yearly_stacks, function(s) s[[common_layers]])

modern_mean_stack <- terra::rast(lapply(common_layers, function(vv) {
  lyr_list <- lapply(yearly_stacks, function(s) s[[vv]])
  terra::app(terra::rast(lyr_list), fun = mean, na.rm = TRUE)
}))

names(modern_mean_stack) <- common_layers
modern_mean_stack <- mask(modern_mean_stack, vect(study_area_utm))

writeRaster(modern_mean_stack, out_pred_stack_modern_tif, overwrite = TRUE)

# =========================
# 6) Convert modern raster stack to grid dataframe
# =========================
pred_df_modern <- as.data.frame(modern_mean_stack, xy = TRUE, na.rm = TRUE)
saveRDS(pred_df_modern, out_pred_grid_modern_rds)

# =========================
# 7) Add dominant_seagrass_type to modern grid (nearest neighbor)
# =========================
pred_df_modern <- readRDS(out_pred_grid_modern_rds)

if (!("dominant_seagrass_type" %in% names(DATA_modern))) {
  stop("dominant_seagrass_type not found in DATA. Remove this section if you are not using it.")
}

cats <- DATA_modern[, c("Longitude","Latitude","dominant_seagrass_type")]
cats <- cats[!is.na(cats$dominant_seagrass_type), ]
cats$dominant_seagrass_type <- as.character(cats$dominant_seagrass_type)

pts_cat <- st_as_sf(cats, coords = c("Longitude","Latitude"), crs = wgs_epsg) %>%
  st_transform(utm_epsg)

grid_sf <- st_as_sf(pred_df_modern, coords = c("x","y"), crs = utm_epsg)

nn <- st_nearest_feature(grid_sf, pts_cat)
pred_cats <- st_drop_geometry(pts_cat[nn, "dominant_seagrass_type"])

pred_full_modern <- cbind(
  x = st_coordinates(grid_sf)[, 1],
  y = st_coordinates(grid_sf)[, 2],
  pred_df_modern[, !(names(pred_df_modern) %in% c("x","y"))],
  dominant_seagrass_type = pred_cats$dominant_seagrass_type
)

pred_full_modern$dominant_seagrass_type[is.na(pred_full_modern$dominant_seagrass_type)] <- "Unknown"
pred_full_modern$dominant_seagrass_type <- as.character(pred_full_modern$dominant_seagrass_type)

saveRDS(pred_full_modern, "predictor_grid_modern_with_cats.rds")

# =========================
# 8) Predict modern probabilities with the FULL trained SDM
# =========================
fit_cls <- readRDS(out_model_rds)
pred_full_modern <- readRDS("predictor_grid_modern_with_cats.rds")

coords_xy <- pred_full_modern[, c("x","y")]

X_new <- pred_full_modern %>%
  dplyr::select(-dplyr::any_of(c("x","y","geometry")))

# add required columns expected by the recipe (they get removed by step_rm)
X_new$source_id <- seq_len(nrow(X_new))
X_new$orig_id   <- X_new$source_id
X_new$Year <- modern_end_year

if ("dominant_seagrass_type" %in% names(X_new)) {
  X_new$dominant_seagrass_type <- as.character(X_new$dominant_seagrass_type)
}

pred_probs <- predict(fit_cls, new_data = X_new, type = "prob")
pred_out <- cbind(coords_xy, pred_probs)

saveRDS(pred_out, "xgb_prob_grid_modern.rds")

r_prob <- rast(pred_out[, c("x","y",".pred_1")], type = "xyz", crs = paste0("EPSG:", utm_epsg))
names(r_prob) <- "prob_presence"

writeRaster(r_prob, out_prob_raster_tif, overwrite = TRUE)

# =========================
# 9) Mapping outputs
# =========================

# ---- Common setup (run once) ----
wgs_crs <- paste0("EPSG:", wgs_epsg)

stopifnot(file.exists(fl_shp_path))

fl_outline <- st_read(fl_shp_path, quiet = TRUE) |>
  st_make_valid() |>
  st_transform(wgs_epsg)

r_prob_wgs <- terra::project(r_prob, wgs_crs, method = "bilinear")
r_prob_wgs <- terra::mask(r_prob_wgs, terra::vect(fl_outline), inverse = TRUE)

# Standard SDM palette: dark blue (low) to dark red (high)
cols <- colorRampPalette(c(
  "#08306B",
  "#2171B5",
  "#6BAED6",
  "#FEE090",
  "#FC8D59",
  "#D73027"
))(100)

# =========================
# 9A) Probability of occurrence map
# =========================
par(
  bg = "white",
  mar = c(4.8, 5.2, 0.8, 7.0),
  mgp = c(2.8, 1.0, 0),
  cex.axis = 1.6,
  cex.lab  = 1.7
)

plot(
  r_prob_wgs,
  main = "",
  col = cols,
  colNA = NA,
  range = c(0, 1.001),
  plg = list(
    at = seq(0, 1, 0.2),
    labels = format(seq(0, 1, 0.2), nsmall = 2),
    cex = 1.6,
    lab.cex = 1.6,
    shrink = 1,      # FULL height
    width = 4.0,     # optional, slightly wider
    inset = c(-0.22, 0)
  
  )
)

plot(st_geometry(fl_outline), add = TRUE, col = "gray85", border = NA)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 1.0)

# =========================
# 9B) Sampling effort (presence vs absence points)
# =========================
pts_sf <- st_transform(pts_sf, wgs_epsg)
pres <- pts_sf[pts_sf$cone_pa == 1, ]
absn <- pts_sf[pts_sf$cone_pa == 0, ]

par(
  bg = "white",
  mar = c(4.8, 5.2, 0.8, 1.0),
  mgp = c(2.8, 1.0, 0),
  cex.axis = 1.6,
  cex.lab  = 1.7
)

plot(
  r_prob_wgs,
  main = "",
  col = NA,
  colNA = NA,
  legend = FALSE,
  axes = TRUE
)

plot(st_geometry(fl_outline), add = TRUE, col = "gray85", border = NA)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 1.0)

plot(st_geometry(absn), add = TRUE, pch = 1,  cex = 0.8, col = "black", lwd = 0.8)
plot(st_geometry(pres), add = TRUE, pch = 16, cex = 0.8, col = "black")

usr <- par("usr")
dx <- usr[2] - usr[1]
dy <- usr[4] - usr[3]

legend(
  x = usr[2] - 0.28 * dx,
  y = usr[4] - 0.01 * dy,
  legend = c("Absence", "Presence"),
  pch = c(1, 16),
  pt.cex = 1.0,
  bty = "n",
  cex = 1.2,
  xjust = 0,
  yjust = 1,
  text.col = "black"
)

# =========================
# 9C) Probability + presence points overlay
# =========================
pres_pts <- DATA %>%
  dplyr::filter(Conasprella.stearnsii > 0) %>%
  st_as_sf(coords = c("Longitude", "Latitude"), crs = 4326) %>%
  st_transform(wgs_epsg)

par(
  bg = "white",
  mar = c(4.8, 5.2, 0.8, 7.0),
  mgp = c(2.8, 1.0, 0),
  cex.axis = 1.6,
  cex.lab  = 1.7
)

plot(
  r_prob_wgs,
  main = "",
  col = cols,
  colNA = NA,
  range = c(0, 1.001),
  plg = list(
    at = seq(0, 1, 0.2),
    labels = format(seq(0, 1, 0.2), nsmall = 2),
    cex = 1.6,
    lab.cex = 1.6,
    shrink = 0.85,
    width = 3.2,
    inset = c(-0.22, 0)
  )
)

plot(st_geometry(fl_outline), add = TRUE, col = "gray85", border = NA)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 1.0)

plot(
  st_geometry(pres_pts),
  add = TRUE,
  pch = 21,
  bg  = "black",
  col = "white",
  cex = 1.1,
  lwd = 1.5
)


# =========================
# Composite figure: Predicted probability map with presence points and two zoomed inset panels
# =========================

# 1) zoom boxes (edit if needed)
ext1 <- terra::ext(-82.75, -82.66, 27.61, 27.71)
ext2 <- terra::ext(-82.62, -82.54, 27.52, 27.60)

# 2) crop rasters (zoom rasters)
r1 <- terra::crop(r_prob_wgs, ext1)
r2 <- terra::crop(r_prob_wgs, ext2)

# 3) crop points to each zoom box
bb1 <- st_as_sfc(st_bbox(c(
  xmin = terra::xmin(ext1), xmax = terra::xmax(ext1),
  ymin = terra::ymin(ext1), ymax = terra::ymax(ext1)
), crs = st_crs(wgs_epsg)))

bb2 <- st_as_sfc(st_bbox(c(
  xmin = terra::xmin(ext2), xmax = terra::xmax(ext2),
  ymin = terra::ymin(ext2), ymax = terra::ymax(ext2)
), crs = st_crs(wgs_epsg)))

pres1 <- pres_pts[st_intersects(pres_pts, bb1, sparse = FALSE), ]
pres2 <- pres_pts[st_intersects(pres_pts, bb2, sparse = FALSE), ]

# 4) layout: LEFT = 2 small panels, RIGHT = big panel
layout(
  matrix(c(2, 1,
           3, 1), nrow = 2, byrow = TRUE),
  widths = c(2.2, 4.8)   # LEFT smaller, RIGHT bigger
)

# ---- RIGHT BIG (Main map) big + legend outside ----
par(bg = "white", mar = c(2.0, 2.2, 0.6, 0.2), mgp = c(1.6, 0.5, 0), cex.axis = 0.9)
plot(r_prob_wgs, main = "", col = cols, colNA = NA, range = c(0, 1.001),
      axes = TRUE)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 0.6)
plot(st_geometry(pres_pts), add = TRUE, pch = 21, bg = "black", col = "white",
     cex = 0.9, lwd = 1.0)

# ---- Top left zoom 1
par(bg = "white", mar = c(0.2, 2.2, 0.2, 0.2), mgp = c(1.6, 0.5, 0), cex.axis = 0.9) 
plot(
  r1,
  col = cols,
  colNA = NA,
  range = c(0, 1.001),
  axes = TRUE,
  legend = FALSE
)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 0.7)
plot(st_geometry(pres1), add = TRUE, pch = 21, bg = "black", col = "white",
     cex = 1.1, lwd = 1.2)

# draw zoom boxes on the main map
rect(terra::xmin(ext1), terra::ymin(ext1), terra::xmax(ext1), terra::ymax(ext1), border = "black", lwd = 2)
rect(terra::xmin(ext2), terra::ymin(ext2), terra::xmax(ext2), terra::ymax(ext2), border = "black", lwd = 2)

# ---- BOTTOM LEFT (Zoom 2) small ----
par(bg = "white", mar = c(0.2, 2.2, 0.2, 0.2), mgp = c(1.6, 0.5, 0), cex.axis = 0.9) 
plot(r2, col = cols, colNA = NA, range = c(0, 1.001),
     legend = FALSE, axes = TRUE)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 0.6)
plot(st_geometry(pres2), add = TRUE, pch = 21, bg = "black", col = "white",
     cex = 0.9, lwd = 1.0)

layout(1)
