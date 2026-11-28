namespace MDNN.Layers
{
    // Input position of a pooling window's maximum; MaxPool's backward sends the gradient there.
    internal struct PoolingIndex
    {
        public int Row;
        public int Col;

        public PoolingIndex(int row, int col)
        {
            Row = row; 
            Col = col;
        }
    }
}
