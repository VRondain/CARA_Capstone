# Data Dictionary

Source dataset: **Hotel Booking Demand** (H1 = resort hotel, H2 = city hotel).

Full academic data dictionary and paper:
https://www.sciencedirect.com/science/article/pii/S2352340918315191

## Raw columns (H1.csv / H2.csv)

| Column | Type | Description |
|---|---|---|
| IsCanceled | Integer | Target. 1 = booking was canceled, 0 = not canceled |
| LeadTime | Integer | Days between booking date and arrival date |
| ArrivalDateYear / Month / WeekNumber / DayOfMonth | Int/String | Arrival date, split into parts |
| StaysInWeekendNights / StaysInWeekNights | Integer | Number of weekend/week nights booked |
| Adults / Children / Babies | Integer | Guest counts |
| Meal | String | Meal plan booked |
| Country | String | Guest's country of origin |
| MarketSegment | String | Market segment designation |
| DistributionChannel | String | Booking distribution channel |
| IsRepeatedGuest | Integer | 1 if guest has booked before |
| PreviousCancellations | Integer | Number of prior canceled bookings by this guest |
| PreviousBookingsNotCanceled | Integer | Number of prior non-canceled bookings |
| ReservedRoomType / AssignedRoomType | String | Room type reserved vs. actually assigned |
| BookingChanges | Integer | Number of changes made to the booking |
| DepositType | String | No Deposit / Non Refund / Refundable |
| Agent / Company | String | Booking agent / company ID |
| DaysInWaitingList | Integer | Days the booking was on a waiting list |
| CustomerType | String | Contract / Group / Transient / Transient-Party |
| ADR | Float | Average Daily Rate |
| RequiredCarParkingSpaces | Integer | Number of parking spaces requested |
| TotalOfSpecialRequests | Integer | Number of special requests made |
| ReservationStatus | String | Final status (Canceled/Check-Out/No-Show) — **dropped before modeling to prevent target leakage**, since it's only known after the outcome |
| ReservationStatusDate | Date | Date of the final status — **dropped for the same reason** |

## Pipeline-derived artifacts

| File | Produced by | Description |
|---|---|---|
| `data/processed/hotel_bookings_cleaned.csv` | `03a_Problem_Statement_and_Data_Cleaning.ipynb` | Nulls/duplicates/outliers handled, 86,406 rows |
| `data/processed/hotel_bookings_train/val_processed.csv` | `03c_Feature_Engineering.ipynb` | Encoded/scaled/binned features, 69,124/17,282 rows, 89 features |
| `data/processed/hotel_bookings_train/val_selected.csv` | `03d_Feature_Selection.ipynb` | 54 features after filter/wrapper/embedded consensus voting |
| `data/processed/train/val_reduced_pca.csv` | `03e_Dimensionality_Reduction.ipynb` | 33 orthogonal PCA components + target |
| `models/best_model.pkl` | `04_Model_Implementation.ipynb` | Final tuned XGBoost classifier — see `models/training_metrics.json` for validation metrics |

Note: all intermediate CSVs above are committed to the repo (not git-ignored) so the pipeline is
inspectable and runnable end-to-end without regenerating each stage. They remain fully
reproducible by re-running the notebooks in order regardless — see `DEPLOYMENT.md` →
"Reproducing the full pipeline".
