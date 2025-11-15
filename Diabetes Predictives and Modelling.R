#Predicted Probability Distributions for Diabetes Outcomes
#load the relevant tidymodels libraries
library(tidymodels) # Modelling and statistical analysis
library(tidyverse) # Data Science & exploration
library(workflows) # Combine data preprocessing steps
library(tune) # Facilitate hyperparameter tuning 
# load the Pima Indians diabetis dataset from the mlbench dataset
library(mlbench) # Machine learning benchmark algorithms
data(PimaIndiansDiabetes) # women diabetis dataset
# rename dataset to have shorter name because lazy
diabetes_orig <- PimaIndiansDiabetes
print(head(diabetes_orig)) # First rows of data
#Histogram of tricep skin fold thickness
ggplot(diabetes_orig) +
  geom_histogram(aes(x = triceps),
                 binwidth = 5,
                 color = "black",   # outline color
                 fill = "skyblue")+  # fill color
                 ggtitle('Histogram of tricep thickness')  

#Cleaning and replacing some values with 0 instead of (NA)
diabetes_clean <- diabetes_orig %>%
  mutate_at(vars(triceps, glucose, pressure, insulin, mass), 
            function(.var) { 
              if_else(condition = (.var == 0), # if true (i.e. the entry is 0)
                      true = as.numeric(NA),  # replace the value with NA
                      false = .var # otherwise leave it as it is
              )
            })
#Split the data into Training and Test
set.seed(234589) # Allows Reproducibility 
# split the data into trainng (75%) and testing (25%)
diabetes_split <- initial_split(diabetes_clean, 
                                prop = 3/4)
diabetes_split # Generate the output
# extract training and testing sets from split
diabetes_train <- training(diabetes_split)
diabetes_test <- testing(diabetes_split)
# create Cross Validation object from training data
diabetes_cv <- vfold_cv(diabetes_train)
# define the recipe for preprocessing
diabetes_recipe <- 
  # which consists of the formula (outcome ~ predictors)
  recipe(diabetes ~ pregnant + glucose + pressure + triceps + 
           insulin + mass + pedigree + age, 
         data = diabetes_clean) %>%
  # and some pre-processing steps
  step_normalize(all_numeric()) %>%
  step_impute_knn(all_predictors())
# Generate the output of the recipe
diabetes_recipe
#Extract the preprocessed dataset
diabetes_train_preprocessed <- diabetes_recipe %>%
  # apply the recipe to the training data
  prep(diabetes_train) %>%
  # extract the pre-processed training dataset
  juice()
diabetes_train_preprocessed # Result of the dataset
#Specify the Model and work on Random Forest
rf_model <- 
  # specify that the model is a random forest
  rand_forest() %>%
  # specify that the `mtry` parameter needs to be tuned
  #Set the arguements
  set_args(mtry = tune()) %>%
  # select the engine/package that underlies the model
  set_engine("ranger", importance = "impurity") %>%
  # choose either the continuous regression or binary classification mode
  set_mode("classification") 
#Work on Linear Regression model
lr_model <- 
  # specify that the model is a random forest
  logistic_reg() %>%
  # select the engine/package that underlies the model
  set_engine("glm") %>%
  # choose either the continuous regression or binary classification mode
  set_mode("classification") 
#Put the Models together in a workflow both Regression and Random
# set the workflow
rf_workflow <- workflow() %>%
  # add the recipe
  add_recipe(diabetes_recipe) %>%
  # add the model
  add_model(rf_model)
#Tune the Parameters
# specify which values to try
#Reference yardstick functions to avoid name clashes
rf_grid <- expand.grid(mtry = c(3, 4, 5))
# extract results
rf_tune_results <- rf_workflow %>%
  tune_grid(resamples = diabetes_cv, #CV object
            grid = rf_grid, # grid of values to try
            metrics = metric_set(yardstick::accuracy, yardstick::roc_auc) # metrics we care about
  )
# print results
rf_tune_results %>%
  collect_metrics()
#Finalize the work
#Add layer to workfow that corresponds with tuned parameter
param_final <- rf_tune_results %>%
  select_best(metric = "accuracy")
param_final # The output
#Then Add the parameter to the workflow
rf_workflow <- rf_workflow %>%
  finalize_workflow(param_final)
#Evaluate the model on the test set
rf_fit <- rf_workflow %>%
  # fit on the training set and evaluate on test set
  last_fit(diabetes_split)
rf_fit # Output
#Retrievig performance metric
test_performance <- rf_fit %>% collect_metrics()
test_performance # Generate the result
# generate predictions from the test set
test_predictions <- rf_fit %>% collect_predictions()
test_predictions # Output
# generate a confusion matrix
test_predictions %>% 
  conf_mat(truth = diabetes, estimate = .pred_class)
#plot distribution of predicted probability distributions
test_predictions %>%
  ggplot() +
  geom_density(aes(x = .pred_pos, fill = diabetes), 
               alpha = 0.5)+
  ggtitle('Density of Predicted probabilitie by Diabetes status')

#Use Purr functions to extract predictions
test_predictions <- rf_fit %>% pull(.predictions)
test_predictions # Output
#Fitting and using the final model
final_model <- fit(rf_workflow, diabetes_clean) 
final_model # Output 
#Predict diabetes status of new woman
new_woman <- tribble(~pregnant, ~glucose, ~pressure, ~triceps, ~insulin, ~mass, ~pedigree, ~age,
                     2, 95, 70, 31, 102, 28.2, 0.67, 47)
new_woman # result
#Running the ROC
rf_fit %>% collect_predictions() %>% 
  roc_curve(truth = diabetes, .pred_pos) %>%
  autoplot()+
  ggtitle("ROC for Random Forest Model on Diabetes Prediction")
#Variable Importance plot
#Identifying key predictors
library(vip) #Constructing Variable importance plots
final_model %>% extract_fit_parsnip() %>% vip(num_features = 8)

