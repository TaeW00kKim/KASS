# ==============================================================================
# generate_synthpop.R
# Generate synthetic data using R's synthpop package (CART-based synthesis)
# ==============================================================================


# --- Load required packages ---
if (!require("synthpop")) install.packages("synthpop")
if (!require("jsonlite")) install.packages("jsonlite")

library(synthpop)
library(jsonlite)

# --- Configuration ---
# Get script directory (works with Rscript)
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("--file=", "", file_arg))))
  }
  return(getwd())
}

# --- Configuration ---
SKIP_DATASETS <- c("Student")
SKIP_SMOOTHING_DATASETS <- c("Shoppers")
BASE_DIR     <- get_script_dir()
DATASETS_DIR <- file.path(BASE_DIR, "..", "Datasets")
RESULTS_DIR  <- file.path(BASE_DIR, "..", "Results")
REPEAT       <- 1
N_SAMPLING   <- 10
TIMEOUT      <- 3600

# --- Helper function: Convert column types based on types.json ---
convert_types <- function(df, types_list) {
  for (col_name in names(types_list)) {
    col_type <- types_list[[col_name]]
    if (col_type == "Category") {
      df[[col_name]] <- as.factor(df[[col_name]])
    } else if (col_type == "Integer") {
      df[[col_name]] <- as.integer(df[[col_name]])
    } else if (col_type == "Real") {
      df[[col_name]] <- as.numeric(df[[col_name]])
    }
  }
  return(df)
}

# --- Helper function: Rename columns to be synthpop-compatible ---
rename_for_synthpop <- function(df) {
  original_names <- names(df)
  new_names <- gsub("[/'()\\-]", "_", original_names)
  new_names <- gsub(" ", "_", new_names)
  names(df) <- new_names
  return(list(df = df, name_mapping = setNames(original_names, new_names)))
}

# --- Helper function: Restore original column names ---
restore_names <- function(df, name_mapping) {
  names(df) <- name_mapping[names(df)]
  return(df)
}

# --- Helper function: Post-process synthetic data to match types ---
post_process <- function(df, types_list) {
  for (col_name in names(types_list)) {
    if (!col_name %in% names(df)) next
    col_type <- types_list[[col_name]]

    if (col_type == "Category") {
      df[[col_name]] <- as.character(df[[col_name]])
    } else if (col_type == "Integer") {
      df[[col_name]] <- as.integer(round(as.numeric(df[[col_name]])))
    } else {
      # Real or other
      df[[col_name]] <- as.numeric(df[[col_name]])
    }
  }
  return(df)
}

# --- Main ---
dataset_names <- list.dirs(RESULTS_DIR, full.names = FALSE, recursive = FALSE)

if (length(dataset_names) == 0) {
  cat("Results folder is empty. Exiting.\n")
  quit(save = "no", status = 0)
}

cat("Found datasets:", paste(dataset_names, collapse = ", "), "\n\n")

for (ds_name in dataset_names) {
  cat("===========================================\n")
  cat("Dataset:", ds_name, "\n")
  cat("===========================================\n")

  csv_path  <- file.path(RESULTS_DIR, ds_name, "train.csv")
  json_path <- file.path(DATASETS_DIR, ds_name, "types.json")

  # Check file existence
  if (!file.exists(csv_path)) {
    cat("  [SKIP] CSV not found:", csv_path, "\n\n")
    next
  }

  if (!file.exists(json_path)) {
    cat("  [SKIP] types.json not found:", json_path, "\n\n")
    next
  }

  if (ds_name %in% SKIP_DATASETS) {
    cat("  [SKIP] Excluded (too slow or optional):", ds_name, "\n\n")
    next
  }

  # Load data
  df <- read.csv(csv_path, stringsAsFactors = FALSE, check.names = FALSE)
  cat("  Original data:", nrow(df), "rows x", ncol(df), "cols\n")

  # Load and apply types
  types_list <- fromJSON(json_path)
  df <- convert_types(df, types_list)

  # Rename columns for synthpop compatibility
  renamed_result <- rename_for_synthpop(df)
  df_renamed <- renamed_result$df
  name_mapping <- renamed_result$name_mapping

  # Smoothing
  smoothing <- if (ds_name %in% SKIP_SMOOTHING_DATASETS) NULL else "spline"

  # Generate synthetic data
  for (i in 1:REPEAT) {
    save_dir <- file.path(RESULTS_DIR, ds_name, "Synthpop", i)
    dir.create(save_dir, recursive = TRUE, showWarnings = FALSE)

    cat("  [", i, "/", REPEAT, "] Running synthpop...\n")

    t_mN <- NA_real_
    setTimeLimit(elapsed = TIMEOUT * N_SAMPLING, transient = TRUE)
    syn_result <- tryCatch({
      syn_t <- system.time({
        res <- syn(
          df_renamed,
          method = "cart",
          seed = i,
          m = N_SAMPLING,
          smoothing = smoothing,
          print.flag = FALSE
        )
      })
      t_mN <- as.numeric(syn_t["elapsed"])
      res
    }, error = function(e) {
      setTimeLimit(elapsed = Inf, transient = TRUE)
      msg <- conditionMessage(e)
      if (grepl("time limit", msg, ignore.case = TRUE)) {
        cat("  [SKIP] Synthesis exceeded 1 hours time limit.\n")
      } else {
        cat("  [ERROR] ", msg, "\n")
        NA_real_
      }
      return(NULL)
    })

    setTimeLimit(elapsed = Inf, transient = TRUE)
    if (is.null(syn_result)) next

    if (!is.na(t_mN) && N_SAMPLING > 1) {
      fit_sampling_avg_time = t_mN / N_SAMPLING
    }

    exec_df <- data.frame(fit_sampling_avg = fit_sampling_avg_time, check.names = FALSE)
    write.csv(exec_df, file.path(save_dir, "execution_time.csv"), row.names = FALSE, quote = FALSE)
    
    syn_list <- syn_result$syn

    if (is.data.frame(syn_list)) syn_list <- list(syn_list)
    for (j in seq_along(syn_list)) {

      # Restore original column names
      syn_df <- restore_names(syn_list[[j]], name_mapping)

      # Post-process types
      syn_df <- post_process(syn_df, types_list)

      # Save synthetic data
      output_path <- file.path(save_dir, paste0("syn_", j, ".csv"))
      write.csv(syn_df, output_path, row.names = FALSE, quote = FALSE)
      cat("  Saved:", output_path, "\n")
    }
  }

  cat("\n")
}

cat("Done.\n")