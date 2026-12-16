# ==============================================
# EAS-508 Project#1 - Real Estate Valuation
# Nuzhat Khan (50742084), Aiza Naeem (50700189), and Purigi Subramanyam Sai Kumar (50744617)
# ==============================================


# ---------- STEP 1: Load the data ----------

# turn on the tool that reads Excel files
library(readxl)
# read the Excel file and save it in a box called re
re <- read_excel("Real estate valuation data set.xlsx")
# make it a normal R table
re <- as.data.frame(re)
# see how many rows and columns we have
dim(re)
# look at the first 6 rows
head(re)


# ---------- STEP 2: Clean the data ----------

# drop the "No" column, it is just a row number
re <- re[, -1]
# give the columns short names
names(re) <- c("date", "age", "dist", "stores", "lat", "lon", "price")
# now we have 7 columns
dim(re)
head(re)
# count missing values in each column
colSums(is.na(re))


# ---------- STEP 3: Explore the data ----------
# smallest, middle, average and biggest value of each column
summary(re)
# correlation between different columns
round(cor(re), 2)


# ---------- STEP 4: Plots ----------

# histogram of price, to see where most prices are
hist(re$price, breaks = 30, col = "lightblue",
     main = "House price", xlab = "price")
# histogram of distance, and of log(distance)
par(mfrow = c(1, 2))
hist(re$dist, breaks = 30, col = "orange", main = "Distance", xlab = "meters")
hist(log(re$dist), breaks = 30, col = "orange", main = "log(Distance)", xlab = "log(meters)")
par(mfrow = c(1, 1))
# scatter plot of price vs each predictor
par(mfrow = c(2, 3))
plot(re$date,      re$price, main = "price vs date",      xlab = "date",      ylab = "price")
plot(re$age,       re$price, main = "price vs age",       xlab = "age",       ylab = "price")
plot(log(re$dist), re$price, main = "price vs log(dist)", xlab = "log(dist)", ylab = "price")
plot(re$stores,    re$price, main = "price vs stores",    xlab = "stores",    ylab = "price")
plot(re$lat,       re$price, main = "price vs lat",       xlab = "lat",       ylab = "price")
plot(re$lon,       re$price, main = "price vs lon",       xlab = "lon",       ylab = "price")
par(mfrow = c(1, 1))


# ---------- STEP 5: Check the outliers ----------

# which row has the biggest price?
which.max(re$price)
# show that whole row
re[which.max(re$price), ]


# ---------- STEP 6: Make the CV folds ----------

# fix the randomness so we get the same folds every time
set.seed(508)
# number of houses
n <- nrow(re)
# LOOCV: every house is its own fold
folds_loocv <- 1:n
# 5-fold: give each house a random group from 1 to 5
folds_5 <- sample(rep(1:5, length.out = n))
# 10-fold: random group from 1 to 10
folds_10 <- sample(rep(1:10, length.out = n))
# check: how many houses in each group?
table(folds_5)
table(folds_10)


# ---------- STEP 7: Cross-validation function ----------

# this function does CV for any model
cv_mse <- function(fit_and_predict, folds) {
# empty box to keep the guess for every house
  guesses <- numeric(n)
# go through each fold one by one
  for (k in unique(folds)) {
# find the houses in this fold
    test_rows <- which(folds == k)
# train on all other houses
    train <- re[-test_rows, ]
# test on the hidden houses
    test <- re[test_rows, , drop = FALSE]
# guess the hidden houses and save the guesses
    guesses[test_rows] <- fit_and_predict(train, test)}
# MSE: average of (real - guess) squared
  mean((re$price - guesses)^2)}
# run one model with all three CV types
run_all_cv <- function(fit_and_predict) {
  c(LOOCV   = cv_mse(fit_and_predict, folds_loocv),
    Fold_5  = cv_mse(fit_and_predict, folds_5),
    Fold_10 = cv_mse(fit_and_predict, folds_10))}


# ---------- STEP 8: Models ----------

# Model 1: simple linear regression, price from distance only
m1_simple <- function(train, test) {
  fit <- lm(price ~ dist, data = train)
  predict(fit, newdata = test)}
run_all_cv(m1_simple)

# Model 2: all 6 predictors, as they are
m2_all <- function(train, test) {
  fit <- lm(price ~ date + age + dist + stores + lat + lon, data = train)
  predict(fit, newdata = test)}

# Model 3: same, but log(dist), because dist was skewed
m3_logdist <- function(train, test) {
  fit <- lm(price ~ date + age + log(dist) + stores + lat + lon, data = train)
  predict(fit, newdata = test)}

# Model 4: model 3 plus age squared, because age had a U shape
m4_poly <- function(train, test) {
  fit <- lm(price ~ date + poly(age, 2) + log(dist) + stores + lat + lon,
            data = train)
  predict(fit, newdata = test)}

# Model 5: model 4 but predict log(price), then undo the log with exp()
m5_logprice <- function(train, test) {
  fit <- lm(log(price) ~ date + poly(age, 2) + log(dist) + stores + lat + lon,
            data = train)
  exp(predict(fit, newdata = test))}

# test all four
run_all_cv(m2_all)
run_all_cv(m3_logdist)
run_all_cv(m4_poly)
run_all_cv(m5_logprice)

library(glmnet)
make_x <- function(d) {
  cbind(date = d$date, age = d$age, age2 = d$age^2,
        logdist = log(d$dist), stores = d$stores,
        lat = d$lat, lon = d$lon)}
# Model 6: ridge (alpha = 0) shrinks all slopes a little
m6_ridge <- function(train, test) {
  fit <- cv.glmnet(make_x(train), train$price, alpha = 0)
  as.numeric(predict(fit, newx = make_x(test), s = "lambda.min"))}
# Model 7: lasso (alpha = 1) can drop weak slopes to zero
m7_lasso <- function(train, test) {
  fit <- cv.glmnet(make_x(train), train$price, alpha = 1)
  as.numeric(predict(fit, newx = make_x(test), s = "lambda.min"))}
# test all
run_all_cv(m6_ridge)
run_all_cv(m7_lasso)

library(gam)
m8_gam <- function(train, test) {
  fit <- gam(price ~ s(date, 4) + s(age, 4) + s(log(dist), 4) + stores +
               s(lat, 4) + s(lon, 4), data = train)
  as.numeric(predict(fit, newdata = test))}
# test it
run_all_cv(m8_gam)

library(randomForest)
library(gbm)
# Model 9: random forest, 500 trees, each split looks at 2 random predictors
m9_rf <- function(train, test) {
  fit <- randomForest(price ~ ., data = train, ntree = 500, mtry = 2)
  predict(fit, newdata = test)}
# Model 10: boosting, 1000 small trees that fix the old trees' mistakes
m10_boost <- function(train, test) {
  fit <- gbm(price ~ ., data = train, distribution = "gaussian",
             n.trees = 1000, interaction.depth = 3,
             shrinkage = 0.01, n.minobsinnode = 10, verbose = FALSE)
  predict(fit, newdata = test, n.trees = 1000)}
# test them
run_all_cv(m9_rf)
run_all_cv(m10_boost)


# ---------- STEP 9: Compare all models ----------

# put all models in one list
models <- list(
  "1. Simple LR (dist)"        = m1_simple,
  "2. Multiple LR (all)"       = m2_all,
  "3. MLR + log(dist)"         = m3_logdist,
  "4. MLR + log(dist) + age^2" = m4_poly,
  "5. Model 4 on log(price)"   = m5_logprice,
  "6. Ridge"                   = m6_ridge,
  "7. Lasso"                   = m7_lasso,
  "8. GAM"                     = m8_gam,
  "9. Random forest"           = m9_rf,
  "10. Boosting"               = m10_boost)
# run CV for every model
results <- t(sapply(models, run_all_cv))
# add RMSE
results <- cbind(results, RMSE_10fold = sqrt(results[, "Fold_10"]))
results <- results[order(results[, "Fold_10"]), ]
round(results, 2)
png("cv_bar.png", width = 1000, height = 600)
par(mar = c(5, 16, 3, 2))
barplot(rev(results[, "Fold_10"]), horiz = TRUE, las = 1,
        col = "steelblue", xlab = "10-fold CV MSE (smaller is better)",
        main = "Estimated test error of each model")
par(mar = c(5, 4, 4, 2))
dev.off()


# ---------- STEP 10: Look inside the best models ----------

# linear model on all data
best_lm <- lm(price ~ date + poly(age, 2, raw = TRUE) + log(dist) +
                stores + lat + lon, data = re)
summary(best_lm)
# GAM on all data
gam_full <- gam(price ~ s(date, 4) + s(age, 4) + s(log(dist), 4) + stores +
                  s(lat, 4) + s(lon, 4), data = re)
png("gam_curves.png", width = 1200, height = 800)
par(mfrow = c(2, 3))
plot(gam_full, se = TRUE, col = "darkgreen")
par(mfrow = c(1, 1))
dev.off()
# random forest on all data
rf_full <- randomForest(price ~ ., data = re, ntree = 500, mtry = 2,
                        importance = TRUE)
importance(rf_full)
png("rf_importance.png", width = 900, height = 600)
varImpPlot(rf_full, main = "Random forest: variable importance")
dev.off()
for (m in 1:6) {
  rf_try <- randomForest(price ~ ., data = re, ntree = 500, mtry = m)
  cat("mtry =", m, " OOB MSE =", round(tail(rf_try$mse, 1), 2), "\n")}















